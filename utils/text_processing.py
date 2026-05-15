"""
Text processing utilities: cleaning, normalization, span conflict resolution.
Extracted from benchmark notebook (triet_15_5.ipynb).
"""

import re
import unicodedata
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

_STRIP_CHARS = frozenset(["\u00ad", "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\ufffd"])
_C1_RE = re.compile(r"[\x80-\x9f]")
_C0_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")


def clean_text_with_mapping(text: str) -> Tuple[str, List[int]]:
    """
    Returns (cleaned_text, char_map) where char_map[i] = original position
    corresponding to cleaned_text[i].
    """
    if not text:
        return text, []

    text = unicodedata.normalize("NFC", text)

    cleaned_chars = []
    char_map = []
    orig_pos = 0

    for ch in text:
        if ch in _STRIP_CHARS:
            orig_pos += 1
            continue
        if _C0_RE.match(ch):
            orig_pos += 1
            continue
        if _C1_RE.match(ch):
            cleaned_chars.append(" ")
            char_map.append(orig_pos)
            orig_pos += 1
            continue
        cleaned_chars.append(ch)
        char_map.append(orig_pos)
        orig_pos += 1

    cleaned = "".join(cleaned_chars)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    final_map = []
    i = 0
    for ch in cleaned:
        while i < len(char_map) and (text[char_map[i]] != ch and not (ch == " " and text[char_map[i]].isspace())):
            i += 1
        final_map.append(char_map[i] if i < len(char_map) else len(text))
        i += 1

    final_map.append(len(text))
    return cleaned, final_map


def clean_text(text: str) -> str:
    """Simple passthrough (placeholder for custom cleaning)."""
    return text


def _find_all_occurrences(text: str, value: str) -> List[Tuple[int, int]]:
    spans, start = [], 0
    while True:
        idx = text.find(value, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(value)))
        start = idx + max(1, len(value))
    return spans


def normalize_predictions(raw_preds, text: str) -> List[Dict]:
    """
    Normalize model output to unified format:
        [{"text": ..., "label": ..., "start": ..., "end": ..., "score": ...}]
    Supports list[dict] (GLiNER) and dict[label -> list] (GLiNER2).
    """
    if raw_preds is None:
        return []

    results: List[Dict] = []

    if isinstance(raw_preds, list):
        for item in raw_preds:
            if not isinstance(item, dict):
                continue
            label = item.get("label") or item.get("entity_group") or item.get("entity") or ""
            start = item.get("start", -1)
            end = item.get("end", -1)
            value = item.get("text") or item.get("value") or item.get("word") or ""
            if not label:
                continue
            score = float(item.get("score") or item.get("probability") or item.get("confidence") or 0.0)
            if start != -1 and end != -1 and 0 <= int(start) < int(end) <= len(text):
                results.append({"text": text[int(start):int(end)], "label": label,
                                "start": int(start), "end": int(end), "score": score})
            elif value:
                for s, e in _find_all_occurrences(text, str(value)):
                    results.append({"text": text[s:e], "label": label, "start": s, "end": e, "score": score})

    elif isinstance(raw_preds, dict):
        entities = raw_preds.get("entities", raw_preds)
        for label, values in entities.items():
            if not isinstance(values, list):
                continue
            for v in values:
                if isinstance(v, dict):
                    s, e = v.get("start"), v.get("end")
                    surface = v.get("text") or v.get("value") or ""
                    sc = float(v.get("score") or v.get("probability") or v.get("confidence") or 0.0)
                    if s is not None and e is not None and 0 <= int(s) < int(e) <= len(text):
                        results.append({"text": text[int(s):int(e)], "label": label,
                                        "start": int(s), "end": int(e), "score": sc})
                    elif surface:
                        for cs, ce in _find_all_occurrences(text, str(surface)):
                            results.append({"text": text[cs:ce], "label": label,
                                            "start": cs, "end": ce, "score": sc})
                else:
                    for cs, ce in _find_all_occurrences(text, str(v)):
                        results.append({"text": text[cs:ce], "label": label,
                                        "start": cs, "end": ce, "score": 0.0})

    best: Dict[tuple, Dict] = {}
    for r in results:
        key = (r["label"], r["start"], r["end"])
        if key not in best or r.get("score", 0.0) > best[key].get("score", 0.0):
            best[key] = r
    return sorted(best.values(), key=lambda x: x["start"])


# ── Label priority for conflict resolution ──────────────────────────────────
_LABEL_PRIORITY: Dict[str, int] = {
    "CRYPTO_ADDRESS": 10,
    "IBAN": 10,
    "CREDIT_CARD_NUMBER": 10,
    "SSN_CCCD_US": 10,
    "SSN_CCCD_VN": 10,
    "IP_ADDRESS_V6": 10,
    "IP_ADDRESS_V4": 10,
    "URL": 10,
    "EMAIL": 10,
    "AMOUNT": 10,
    "AGE": 10,
}


def resolve_span_conflicts(
    entities: List[Dict],
    strategy: str = "score_first",
    rule_labels: Optional[set] = None,
) -> List[Dict]:
    """
    Remove overlapping/nested spans to reduce FP.

    Strategies:
    - "score_first": prioritize higher score; ties broken by span length.
    - "longest_first": prioritize longest span; ties broken by score.
    - "rule_first": rule-based spans always win.
    """
    if not entities:
        return []

    from utils.rule_detector import RULE_BASED_LABELS
    _rule_labels = rule_labels if rule_labels is not None else RULE_BASED_LABELS

    def _sort_key(e: Dict):
        is_rule = 1 if e["label"] in _rule_labels else 0
        score = 1.0 if is_rule else float(e.get("score") or 0.0)
        length = e["end"] - e["start"]
        prio = _LABEL_PRIORITY.get(e["label"], 0)

        if strategy == "score_first":
            return (is_rule, score, prio, length)
        elif strategy == "longest_first":
            return (is_rule, length, score, prio)
        else:  # rule_first
            return (is_rule, prio, score, length)

    ranked = sorted(entities, key=_sort_key, reverse=True)

    kept: List[Dict] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        for (ks, ke) in occupied:
            if s < ke and e > ks:
                return True
        return False

    for ent in ranked:
        s, e = ent["start"], ent["end"]
        if not _overlaps(s, e):
            kept.append(ent)
            occupied.append((s, e))

    return sorted(kept, key=lambda x: x["start"])


def apply_advanced_postprocessing(entities: List[Dict], original_text: str) -> List[Dict]:
    """
    1. Remove TIME/DATE inside square brackets [ ].
    2. Keep PREFIX only when immediately followed by PERSONAL_NAME.
    """
    if not entities:
        return []

    sorted_ents = sorted(entities, key=lambda x: x['start'])
    final_entities = []

    for i, ent in enumerate(sorted_ents):
        label = ent["label"]
        start = ent["start"]
        end = ent["end"]

        if label in ["TIME", "DATE"]:
            prev_char = original_text[start - 1] if start > 0 else ""
            next_char = original_text[end] if end < len(original_text) else ""
            if prev_char == "[" and next_char == "]":
                continue

        if label == "PREFIX":
            has_person_after = False
            if i + 1 < len(sorted_ents):
                next_ent = sorted_ents[i + 1]
                if next_ent["label"] == "PERSONAL_NAME":
                    gap = next_ent["start"] - end
                    if 0 <= gap <= 3:
                        has_person_after = True
            if not has_person_after:
                continue

        final_entities.append(ent)

    return final_entities
