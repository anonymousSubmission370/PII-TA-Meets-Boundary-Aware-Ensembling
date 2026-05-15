"""
Rule-based PII Detector — high-precision regex + contextual patterns.
Extracted from benchmark notebook (triet_15_5.ipynb).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Pattern, Set
from urllib.parse import urlparse


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PIIMatch:
    entity_type: str
    value: str
    start: int
    end: int
    source: str
    normalized: str | None = None


@dataclass(frozen=True)
class RegexRule:
    entity_type: str
    pattern: Pattern[str]
    validator: Callable[[str], bool]
    normalizer: Callable[[str], str] | None = None


# ── Constants ─────────────────────────────────────────────────────────────────

LEVEL1_HIGH_PRECISION_RULEBASE_ENTITY_TYPES = frozenset({
    "ACCOUNT_NUMBER",
    "BIC_SWIFT",
    "CREDIT_CARD_CVV",
    "EMAIL",
    "GPS_COORDINATE",
    "PASSWORD",
    "PHONE_NUMBER",
    "PIN",
    "SSN_CCCD",
    "TAX_ID",
    "URL"
})

DEFAULT_RULEBASE_ALLOWED_ENTITY_TYPES = LEVEL1_HIGH_PRECISION_RULEBASE_ENTITY_TYPES

RULE_BASED_LABELS: Set[str] = set(DEFAULT_RULEBASE_ALLOWED_ENTITY_TYPES)

ACTIVE_RULEBASE_BLOCKING_OVERLAPS = {
    "ACCOUNT_NUMBER": frozenset({"BIC_SWIFT", "PHONE_NUMBER", "SSN_CCCD"}),
    "PHONE_NUMBER": frozenset({"ACCOUNT_NUMBER", "BIC_SWIFT", "SSN_CCCD", "TAX_ID"}),
    "PIN": frozenset({"PHONE_NUMBER", "CREDIT_CARD_CVV"}),
    "EMAIL": frozenset({"URL"}),
}

CONTEXT_NORMALIZE_AS_TEXT_ENTITY_TYPES = frozenset({"PASSWORD", "TAX_ID"})

ISO_COUNTRY_CODES = {
    "AD","AE","AF","AG","AI","AL","AM","AO","AR","AS","AT","AU","AW","AX","AZ",
    "BA","BB","BD","BE","BF","BG","BH","BI","BJ","BL","BM","BN","BO","BQ","BR",
    "BS","BT","BV","BW","BY","BZ","CA","CC","CD","CF","CG","CH","CI","CK","CL",
    "CM","CN","CO","CR","CU","CV","CW","CX","CY","CZ","DE","DJ","DK","DM","DO",
    "DZ","EC","EE","EG","EH","ER","ES","ET","FI","FJ","FK","FM","FO","FR","GA",
    "GB","GD","GE","GF","GG","GH","GI","GL","GM","GN","GP","GQ","GR","GS","GT",
    "GU","GW","GY","HK","HM","HN","HR","HT","HU","ID","IE","IL","IM","IN","IO",
    "IQ","IR","IS","IT","JE","JM","JO","JP","KE","KG","KH","KI","KM","KN","KP",
    "KR","KW","KY","KZ","LA","LB","LC","LI","LK","LR","LS","LT","LU","LV","LY",
    "MA","MC","MD","ME","MF","MG","MH","MK","ML","MM","MN","MO","MP","MQ","MR",
    "MS","MT","MU","MV","MW","MX","MY","MZ","NA","NC","NE","NF","NG","NI","NL",
    "NO","NP","NR","NU","NZ","OM","PA","PE","PF","PG","PH","PK","PL","PM","PN",
    "PR","PS","PT","PW","PY","QA","RE","RO","RS","RU","RW","SA","SB","SC","SD",
    "SE","SG","SH","SI","SJ","SK","SL","SM","SN","SO","SR","SS","ST","SV","SX",
    "SY","SZ","TC","TD","TF","TG","TH","TJ","TK","TL","TM","TN","TO","TR","TT",
    "TV","TW","TZ","UA","UG","UM","US","UY","UZ","VA","VC","VE","VG","VI","VN",
    "VU","WF","WS","YE","YT","ZA","ZM","ZW",
}

COMMON_NON_SECRET_PASSWORD_VALUES = {
    "change","default","disabled","error","expired","invalid","missing","new",
    "none","null","old","optional","redacted","required","reset","same","set",
    "temporary","unknown","updated",
}


# ── Normalizers ───────────────────────────────────────────────────────────────

def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def strip_number_separators(value: str) -> str:
    return re.sub(r"[\s-]", "", value).strip()


def normalize_phone(value: str) -> str:
    compact = re.sub(r"[().\s-]", "", value)
    if value.strip().startswith("+"):
        return "+" + compact.lstrip("+")
    return compact


# ── Validators ────────────────────────────────────────────────────────────────

def is_valid_url(value: str) -> bool:
    candidate = value.strip().rstrip("\"')")
    if candidate.lower().startswith("www."):
        candidate = "https://" + candidate
    try:
        parsed = urlparse(candidate)
    except Exception:
        return False
    if not (parsed.scheme in {"http", "https", "ftp"} and parsed.netloc):
        return False
    if "." not in parsed.netloc.lstrip("["):
        return False
    return True


def is_valid_email(value: str) -> bool:
    if ".." in value:
        return False
    local, _, domain = value.rpartition("@")
    if not local or not domain or "." not in domain:
        return False
    return not domain.startswith(".") and not domain.endswith(".")


def is_valid_phone(value: str) -> bool:
    candidate = value.strip()
    digits = re.sub(r"\D", "", candidate)
    groups = re.findall(r"\d+", candidate)
    separator_count = len(re.findall(r"[\s().-]", candidate))
    has_plus = candidate.startswith("+")
    has_parentheses = "(" in candidate or ")" in candidate

    if not (8 <= len(digits) <= 15):
        return False
    if len(groups) < 3:
        return False
    if any(len(group) > 4 for group in groups):
        return False
    if groups and len(groups[-1]) < 3:
        return False
    if not has_plus and len(digits) > 11:
        return False
    if not has_plus and not has_parentheses and separator_count < 2:
        return False
    if re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", candidate):
        return False
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}(?:\s+\d{1,2})?", candidate):
        return False
    return True


def is_valid_ssn(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area in {"000", "666"} or area.startswith("9"):
        return False
    if group == "00" or serial == "0000":
        return False
    return True


def is_valid_cccd(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return len(digits) in {9, 12}


def luhn_check(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(digits[::-1]):
        number = int(digit)
        if index % 2 == 1:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def is_valid_tax_id(value: str) -> bool:
    compact = re.sub(r"[\s-]", "", value)
    if not (8 <= len(compact) <= 20 and any(ch.isdigit() for ch in compact)):
        return False
    if re.fullmatch(r"[A-Z]+", compact, re.IGNORECASE):
        return False
    return True


def is_valid_account_number(value: str) -> bool:
    compact = re.sub(r"[\s-]", "", value)
    if not (6 <= len(compact) <= 34 and any(ch.isdigit() for ch in compact)):
        return False
    if re.fullmatch(r"[A-Z]+", compact, re.IGNORECASE):
        return False
    digit_ratio = sum(ch.isdigit() for ch in compact) / len(compact)
    if digit_ratio < 0.6:
        return False
    if luhn_check(value):
        return False
    if is_valid_ssn(value) or is_valid_cccd(value) or is_valid_phone(value):
        return False
    return True


def is_valid_swift(value: str) -> bool:
    candidate = value.upper()
    if len(candidate) not in {8, 11}:
        return False
    if not re.fullmatch(r"[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}([A-Z0-9]{3})?", candidate):
        return False
    if candidate[4:6] not in ISO_COUNTRY_CODES:
        return False
    common_words = {
        "USERNAME", "PASSWORD", "LOCATION", "QUESTION", "FOOTBALL",
        "BUSINESS", "CHILDREN", "CUSTOMER", "DOCUMENT", "DOWNLOAD",
        "COMPUTER", "INTERNET", "MATERIAL", "SOFTWARE", "STANDARD",
        "VIETCOMBANK", "TECHCOMBANK", "AGRIBANK",
    }
    return candidate not in common_words


def is_valid_gps(value: str) -> bool:
    parts = re.split(r"[,;]\s*", value.strip())
    if len(parts) != 2:
        return False
    try:
        lat = float(re.sub(r"[°NSEW\s]", "", parts[0]))
        lon = float(re.sub(r"[°NSEW\s]", "", parts[1]))
        return -90 <= lat <= 90 and -180 <= lon <= 180
    except (ValueError, TypeError):
        return False


def is_valid_pin(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 4 <= len(digits) <= 6 and digits.isdigit()


def is_valid_password(value: str) -> bool:
    candidate = value.strip().strip("\"'")
    if not 6 <= len(candidate) <= 64:
        return False
    if candidate.lower() in COMMON_NON_SECRET_PASSWORD_VALUES:
        return False
    has_letter = any(ch.isalpha() for ch in candidate)
    has_digit = any(ch.isdigit() for ch in candidate)
    has_symbol = any(not ch.isalnum() for ch in candidate)
    if not has_letter:
        return False
    return (has_digit or has_symbol) or len(candidate) >= 12


# ── RulebasePIIDetector ───────────────────────────────────────────────────────

class RulebasePIIDetector:
    def __init__(self, allowed_entity_types: set[str] | None = None) -> None:
        requested = allowed_entity_types or DEFAULT_RULEBASE_ALLOWED_ENTITY_TYPES
        self.allowed_entity_types = frozenset(requested)
        self.regex_rules = self._build_regex_rules()

    def _is_enabled(self, entity_type: str) -> bool:
        return entity_type in self.allowed_entity_types

    def _build_regex_rules(self) -> list[RegexRule]:
        rules = [
            RegexRule(
                entity_type="EMAIL",
                pattern=re.compile(
                    r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,63}(?![\w-])",
                    re.IGNORECASE,
                ),
                validator=is_valid_email,
            ),
            RegexRule(
                entity_type="PHONE_NUMBER",
                pattern=re.compile(
                    r"(?<![\w@])(?:\+\d{1,3}[\s().-]*(?:\(?\d{1,4}\)?[\s().-]*){2,4}\d{2,4}|\(\d{2,4}\)[\s().-]*\d{2,4}(?:[\s().-]*\d{2,4}){1,3})(?![\w@])"
                ),
                validator=is_valid_phone,
                normalizer=normalize_phone,
            ),
            RegexRule(
                entity_type="SSN_CCCD",
                pattern=re.compile(r"\b(?!000|666|9\d\d)\d{3}-\d{2}-\d{4}\b"),
                validator=is_valid_ssn,
            ),
            RegexRule(
                entity_type="SSN_CCCD",
                pattern=re.compile(r"\b0\d{2}[0-3]\d{8}\b"),
                validator=is_valid_cccd,
            ),
            RegexRule(
                entity_type="URL",
                pattern=re.compile(
                    r"(?i)(?:(?:https?|ftp)://)[^\s<>\"'(){}\[\]|\\^`]+"
                    r"|(?<![\w@])www\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
                    r"(?:\.[a-z]{2,})+(?:/[^\s<>\"'(){}\[\]|\\^`]*)?(?![\w-])",
                ),
                validator=is_valid_url,
            ),
        ]
        return [r for r in rules if self._is_enabled(r.entity_type)]

    def _detect_regex_matches(self, text: str) -> list[PIIMatch]:
        matches: list[PIIMatch] = []
        for rule in self.regex_rules:
            for found in rule.pattern.finditer(text):
                raw_value = found.group(0).strip()
                cleaned_value, end = self._trim_trailing_punctuation(raw_value, found.end())
                if not cleaned_value or not rule.validator(cleaned_value):
                    continue
                matches.append(PIIMatch(
                    entity_type=rule.entity_type,
                    value=cleaned_value,
                    start=found.start(),
                    end=end,
                    source="regex",
                    normalized=rule.normalizer(cleaned_value) if rule.normalizer else cleaned_value,
                ))
        return matches

    def _detect_contextual_matches(self, text: str) -> list[PIIMatch]:
        matches: list[PIIMatch] = []
        contextual_specs = [
            (
                "PHONE_NUMBER",
                re.compile(
                    r"(?i)\b(?:phone(?:\s+number)?|mobile|cell(?:phone)?|tel(?:ephone)?|fax|hotline|contact(?:\s+number)?|sdt|so\s*dien\s*thoai|dien\s*thoai)\b"
                    r"\s*[:#-]?\s*(\+?\d(?:[\d\s().-]{6,20}\d))"
                ),
                is_valid_phone,
            ),
            (
                "ACCOUNT_NUMBER",
                re.compile(
                    r"(?i)\b(?:account(?:\s+number)?|acct|a/c|bank\s+account|routing(?:\s+number)?|bank\s+routing(?:\s+number)?|số\s+tài\s+khoản|stk|Kontonummer|Konto(?:[-\s]?Nr\.?))\b"
                    r"\s*[:#-]?\s*([A-Z0-9](?:[A-Z0-9 -]*[A-Z0-9])?)(?=\s|[,.\n;]|$)"
                ),
                is_valid_account_number,
            ),
            (
                "TAX_ID",
                re.compile(
                    r"(?i)\b(?:tax\s*(?:id|identification)(?:\s*(?:number|no\.?))?|taxpayer\s*id|tin|ein|vat(?:\s*(?:id|number))?|mã\s*số\s*thuế|mst|ma\s*so\s*thue|Steuer(?:[-\s]?(?:ID|Identifikationsnummer|Nr|nummer))?|St[-.]?Nr\.?)\b"
                    r"\s*[:#-]?\s*([A-Z0-9][A-Z0-9 -]{7,19})"
                ),
                is_valid_tax_id,
            ),
            (
                "SSN_CCCD",
                re.compile(
                    r"(?i)\b(?:ssn|social\s*security(?:\s*number)?|cccd|cmnd|citizen\s*(?:id|identification)|national\s*id|căn\s*cước(?:\s*công\s*dân)?|số\s*(?:cccd|cmnd)|Sozialversicherungsnummer|Personalausweis(?:[-\s]?Nr\.?)?)\b"
                    r"\s*[:#-]?\s*(\d{12}|\d{9}|\d{3}-\d{2}-\d{4})"
                ),
                lambda value: is_valid_ssn(value) or is_valid_cccd(value),
            ),
            (
                "PIN",
                re.compile(
                    r"(?i)\b(?:pin(?:\s*(?:code|number|no\.?))?|mã\s*pin|ma\s*pin|PIN[-\s]?(?:Code|Nummer))\b"
                    r"\s*[:#-]?\s*(\d{4,6})"
                ),
                is_valid_pin,
            ),
            (
                "PASSWORD",
                re.compile(
                    r"(?i)\b(?:password|pass(?:\s*word)?|pw|passcode|api[_ -]?key|mật\s*khẩu|mat\s*khau|Passwort|Kennwort)\b"
                    r"\s*(?:[:#=]|is|was)\s*[\"']?([^\s\"'<>]{6,64})[\"']?"
                ),
                is_valid_password,
            ),
            (
                "CREDIT_CARD_CVV",
                re.compile(
                    r"(?i)\b(?:cvv|cvc|cvv2|cvc2|security\s*code|mã\s*bảo\s*mật|Sicherheitscode|Prüfnummer)\b"
                    r"\s*[:#-]?\s*(\d{3,4})"
                ),
                lambda value: 3 <= len(value) <= 4,
            ),
            (
                "BIC_SWIFT",
                re.compile(
                    r"(?i)\b(?:swift(?:\s*code)?|bic(?:\s*code)?|mã\s*swift|SWIFT[-/\s]?BIC|BIC[-/\s]?SWIFT)\b"
                    r"\s*[:#-]?\s*([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)"
                ),
                is_valid_swift,
            ),
            (
                "GPS_COORDINATE",
                re.compile(
                    r"(?i)\b(?:gps|tọa\s*độ|toa\s*do|coordinates?|lat(?:itude)?\s*[/,]\s*(?:long|lng|longitude)|vị\s*trí\s*GPS)\b"
                    r"\s*[:#-]?\s*([-+]?\d{1,3}\.\d{4,8}°?\s*[NSEW]?\s*[,;]\s*[-+]?\d{1,3}\.\d{4,8}°?\s*[NSEW]?)"
                ),
                is_valid_gps,
            ),
            (
                "URL",
                re.compile(
                    r"(?i)\b(?:website|url|link|homepage|trang\s*web|địa\s*chỉ\s*web"
                    r"|xem\s*(?:tại|tại\s*đây)|truy\s*cập|visit|see|Webseite|Homepage)\b"
                    r"\s*[:#-]?\s*((?:https?|ftp)://[^\s<>\"'(){}\[\]|\\^`]+"
                    r"|www\.[a-z0-9][a-z0-9-]{0,61}[a-z0-9]?(?:\.[a-z]{2,})+(?:/[^\s<>\"'(){}\[\]]*)?)",
                ),
                is_valid_url,
            ),
        ]

        for entity_type, pattern, validator in contextual_specs:
            if not self._is_enabled(entity_type):
                continue
            for found in pattern.finditer(text):
                raw_value = found.group(1)
                cleaned_value, adjusted_end = self._trim_trailing_punctuation(raw_value, found.end(1))
                value = normalize_space(cleaned_value)
                if not value or not validator(value):
                    continue
                normalized = strip_number_separators(value)
                if entity_type in CONTEXT_NORMALIZE_AS_TEXT_ENTITY_TYPES:
                    normalized = normalize_space(value)
                matches.append(PIIMatch(
                    entity_type=entity_type,
                    value=value,
                    start=found.start(1),
                    end=adjusted_end,
                    source="context",
                    normalized=normalized,
                ))
        return matches

    @staticmethod
    def _spans_overlap(left: PIIMatch, right: PIIMatch) -> bool:
        return max(left.start, right.start) < min(left.end, right.end)

    @staticmethod
    def _match_confidence_rank(item: PIIMatch) -> int:
        return 0 if item.source == "context" else 1

    def _deduplicate(self, matches: list[PIIMatch]) -> list[PIIMatch]:
        ordered = sorted(
            matches,
            key=lambda item: (
                self._match_confidence_rank(item),
                -(item.end - item.start),
                item.start,
                item.entity_type,
            ),
        )
        results: list[PIIMatch] = []
        seen: set[tuple[str, int, int, str]] = set()

        for item in ordered:
            key = (item.entity_type, item.start, item.end, item.value.lower())
            if key in seen:
                continue
            blocked = False
            for existing in results:
                if not self._spans_overlap(existing, item):
                    continue
                if existing.entity_type == item.entity_type:
                    blocked = True
                    break
                if existing.entity_type in ACTIVE_RULEBASE_BLOCKING_OVERLAPS.get(item.entity_type, frozenset()):
                    blocked = True
                    break
                if self._match_confidence_rank(existing) <= self._match_confidence_rank(item):
                    blocked = True
                    break
            if blocked:
                continue
            seen.add(key)
            results.append(item)

        return sorted(results, key=lambda item: (item.start, item.end, item.entity_type))

    def detect(self, text: str) -> list[PIIMatch]:
        matches: list[PIIMatch] = []
        matches.extend(self._detect_regex_matches(text))
        matches.extend(self._detect_contextual_matches(text))
        return self._deduplicate(matches)

    @staticmethod
    def _trim_trailing_punctuation(value: str, end: int) -> tuple[str, int]:
        trimmed = value.rstrip(".,;:)]}")
        return trimmed, end - (len(value) - len(trimmed))


# ── Public interface ──────────────────────────────────────────────────────────

def detect_by_rules(text: str, allowed_labels: List[str]) -> List[Dict]:
    """
    Detect PII entities using rule-based patterns.
    Returns list of {"text": str, "label": str, "start": int, "end": int}.
    """
    detector = RulebasePIIDetector(allowed_entity_types=set(allowed_labels))
    results: List[Dict] = []
    for match in detector.detect(text):
        results.append({
            "text": match.value,
            "label": match.entity_type,
            "start": match.start,
            "end": match.end,
        })
    return results
