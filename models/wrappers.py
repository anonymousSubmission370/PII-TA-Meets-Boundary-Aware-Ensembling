"""
Model wrappers for inference/benchmark — GLiNER2, GLiNER2Finetuned, GLiNER, mmBERT.
Extracted from benchmark notebook (triet_15_5.ipynb).
"""

import gc
import os
import re
from typing import Dict, List, Optional

import torch
from huggingface_hub import snapshot_download

from utils.text_processing import (
    apply_advanced_postprocessing,
    clean_text,
    clean_text_with_mapping,
    normalize_predictions,
    resolve_span_conflicts,
)
from utils.rule_detector import detect_by_rules


# ── Improved tokenizer pattern for GLiNER2 ───────────────────────────────────
_IMPROVED_PATTERN = re.compile(
    r"""(?:https?://[^\s]+|www\.[^\s]+)
    |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
    |@[a-z0-9_]+
    |(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}
    |(?:[0-9a-f]{1,4}:){1,7}:
    |[0-9a-f]{2}(?::[0-9a-f]{2}){5}
    |:(?::[0-9a-f]{1,4}){1,7}
    |[-+]?\d+\.\d+\s*[NSEW]
    |[a-z0-9_-]{10,}\.[a-z0-9_-]{10,}\.[a-z0-9_-]{10,}
    |\w+(?:[-_]\w+)*
    |\S""",
    re.VERBOSE | re.IGNORECASE,
)


def _patch_gliner2_tokenizer():
    """Patch GLiNER2 WhitespaceTokenSplitter with improved pattern."""
    try:
        from gliner2.processor import WhitespaceTokenSplitter
        WhitespaceTokenSplitter._PATTERN = _IMPROVED_PATTERN
    except ImportError:
        pass


# ── Base class ────────────────────────────────────────────────────────────────

class _BaseWrapper:
    """Mixin for GPU cleanup."""

    def cleanup(self):
        if hasattr(self, "model"):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def _run_model(self, text: str, label_input):
        """Call model with fallback when threshold param not supported."""
        raw = None
        for method in ("predict_entities", "extract_entities"):
            fn = getattr(self.model, method, None)
            if fn is None:
                continue
            try:
                raw = fn(text, label_input, threshold=self.threshold)
            except TypeError:
                raw = fn(text, label_input)
            break
        return raw


# ── GLiNER2 with LoRA adapter ────────────────────────────────────────────────

class GLiNER2Wrapper(_BaseWrapper):
    """GLiNER2 base + LoRA adapter inference wrapper."""

    def __init__(
        self,
        model_name: str = "fastino/gliner2-base-v1",
        adapter_repo: str = "quynong/gliner2-ai45000en-pii-lora",
        checkpoint_folder: Optional[str] = "best",
        use_label_description: bool = False,
        use_rules: bool = True,
        threshold: float = 0.3,
        MAX_SPAN: int = 22,
    ):
        from gliner2 import GLiNER2

        _patch_gliner2_tokenizer()

        self.use_label_description = use_label_description
        self.use_rules = use_rules
        self.threshold = threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading base model: {model_name}")
        self.model = GLiNER2.from_pretrained(model_name)
        self.model.config.max_width = MAX_SPAN
        self.model.max_width = MAX_SPAN
        self.model.span_rep.span_rep_layer.max_width = MAX_SPAN

        print(f"Downloading adapter: {adapter_repo}")
        repo_path = snapshot_download(repo_id=adapter_repo)

        if checkpoint_folder:
            candidate = os.path.join(repo_path, checkpoint_folder)
            if os.path.exists(os.path.join(candidate, "adapter_config.json")):
                adapter_path = candidate
                print(f"Using checkpoint folder: {checkpoint_folder}")
            else:
                print(f"Warning: '{checkpoint_folder}/' not found, using repo root")
                adapter_path = repo_path
        else:
            adapter_path = repo_path
            print("Using adapter at repo root (no checkpoint_folder)")

        if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
            raise FileNotFoundError(
                f"adapter_config.json not found at: {adapter_path}"
            )

        print(f"Loading LoRA adapter from: {adapter_path}")
        self.model.load_adapter(adapter_path)
        self.model.to(self.device).eval()

    def predict(
        self,
        text: str,
        labels: List[str],
        label_descriptions: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        text = clean_text(text)

        label_input = labels
        if self.use_label_description and label_descriptions:
            label_input = {k: v for k, v in label_descriptions.items() if k in labels}

        raw = self._run_model(text, label_input)
        model_preds = normalize_predictions(raw, text)

        rule_preds: List[Dict] = []
        if self.use_rules:
            for e in detect_by_rules(text, labels):
                rule_preds.append({**e, "score": 1.0})

        combined = rule_preds + model_preds
        return resolve_span_conflicts(combined, strategy="rule_first")


# ── GLiNER2 fully fine-tuned ─────────────────────────────────────────────────

class GLiNER2FinetunedWrapper(_BaseWrapper):
    """GLiNER2 fully fine-tuned (no separate LoRA adapter)."""

    def __init__(
        self,
        finetuned_repo: str = "quynong/gliner2-rosenxt",
        checkpoint: str = "best",
        use_label_description: bool = False,
        use_rules: bool = True,
        threshold: float = 0.3,
        MAX_SPAN: int = 22,
    ):
        from gliner2 import GLiNER2

        _patch_gliner2_tokenizer()

        self.use_label_description = use_label_description
        self.use_rules = use_rules
        self.threshold = threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading model from: {finetuned_repo}")
        self.model = GLiNER2.from_pretrained(finetuned_repo)
        self.model.config.max_width = MAX_SPAN
        self.model.max_width = MAX_SPAN
        self.model.span_rep.span_rep_layer.max_width = MAX_SPAN
        self.model.to(self.device).eval()

    def predict(
        self,
        text: str,
        labels: List[str],
        label_descriptions: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        cleaned_text, char_map = clean_text_with_mapping(text)

        label_input = labels
        if self.use_label_description and label_descriptions:
            label_input = {k: v for k, v in label_descriptions.items() if k in labels}

        raw = self._run_model(cleaned_text, label_input)
        model_preds = normalize_predictions(raw, cleaned_text)

        rule_preds: List[Dict] = []
        if self.use_rules:
            for e in detect_by_rules(cleaned_text, labels):
                rule_preds.append({**e, "score": 1.0})

        combined = rule_preds + model_preds
        resolved = resolve_span_conflicts(combined, strategy="rule_first")

        # Map back to original text
        for pred in resolved:
            s, e = pred["start"], pred["end"]
            pred["start"] = char_map[s]
            pred["end"] = char_map[e]
            pred["text"] = text[pred["start"]:pred["end"]]

        final_processed = apply_advanced_postprocessing(resolved, text)
        return final_processed


# ── GLiNER v1 ─────────────────────────────────────────────────────────────────

class GLiNERWrapper(_BaseWrapper):
    """GLiNER v1 — no rule-based augmentation."""

    def __init__(self, model_name: str = "nvidia/gliner-PII", threshold: float = 0.3):
        from gliner import GLiNER

        self.threshold = threshold
        print(f"Loading GLiNER: {model_name}")
        self.model = GLiNER.from_pretrained(model_name).eval()
        if torch.cuda.is_available():
            self.model.to("cuda")

    def predict(
        self,
        text: str,
        labels: List[str],
        label_descriptions: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        text = clean_text(text)
        raw = self.model.predict_entities(text, labels, threshold=self.threshold)
        preds = normalize_predictions(raw, text)
        return resolve_span_conflicts(preds, strategy="score_first")


# ── mmBERT / XLM-RoBERTa fine-tuned NER ──────────────────────────────────────

class mmBERTWrapper(_BaseWrapper):
    """
    Wrapper for fine-tuned token classification models (mBERT, XLM-R, etc.)
    stored at a HuggingFace repo with subfolder structure.
    """

    def __init__(
        self,
        hf_repo: str = "quynong/multilingual",
        subfolder: str = "jhu-clsp-mmBERT-base",
        threshold: float = 0.0,
        use_rules: bool = False,
        aggregation_strategy: str = "first",
        stride: int = 128,
        device: Optional[str] = None,
    ):
        from transformers import AutoConfig, AutoTokenizer, AutoModelForTokenClassification, pipeline

        self.threshold = threshold
        self.use_rules = use_rules
        self.aggregation_strategy = aggregation_strategy
        self.stride = stride
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[mmBERTWrapper] Loading config: {hf_repo}/{subfolder}")
        config = AutoConfig.from_pretrained(hf_repo, subfolder=subfolder)

        if not hasattr(config, "id2label") or len(config.id2label) <= 1:
            raise ValueError(
                f"Config at {hf_repo}/{subfolder} has no NER id2label. "
                "Ensure you pushed a fine-tuned checkpoint."
            )

        self.id2label: Dict[int, str] = {int(k): v for k, v in config.id2label.items()}
        self.label2id: Dict[str, int] = {v: int(k) for k, v in self.id2label.items()}
        print(f"[mmBERTWrapper] Labels ({len(self.id2label)}): {list(self.id2label.values())}")

        print(f"[mmBERTWrapper] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(hf_repo, subfolder=subfolder)

        print(f"[mmBERTWrapper] Loading model...")
        self.model = AutoModelForTokenClassification.from_pretrained(
            hf_repo,
            subfolder=subfolder,
            config=config,
            ignore_mismatched_sizes=False,
        )
        self.model.to(self.device).eval()

        self._pipeline = pipeline(
            task="ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy=self.aggregation_strategy,
            device=0 if self.device == "cuda" else -1,
            stride=self.stride,
        )
        print(f"[mmBERTWrapper] Ready | device={self.device} | "
              f"labels={len(self.id2label)} | strategy={aggregation_strategy}")

    def predict(
        self,
        text: str,
        labels: Optional[List[str]] = None,
        label_descriptions: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        cleaned_text, char_map = clean_text_with_mapping(text)
        if not cleaned_text.strip():
            return []

        raw: List[Dict] = self._pipeline(cleaned_text)

        preds: List[Dict] = []
        for ent in raw:
            label = ent.get("entity_group") or ent.get("entity", "")
            if label.startswith(("B-", "I-", "S-", "E-")):
                label = label[2:]
            score = float(ent.get("score", 1.0))
            if score < self.threshold:
                continue
            if labels and label not in labels:
                continue
            preds.append({
                "text": ent["word"],
                "label": label,
                "start": int(ent["start"]),
                "end": int(ent["end"]),
                "score": score,
            })

        rule_preds: List[Dict] = []
        if self.use_rules and labels:
            for e in detect_by_rules(cleaned_text, labels):
                rule_preds.append({**e, "score": 1.0})

        combined = rule_preds + preds
        resolved = resolve_span_conflicts(
            combined,
            strategy="rule_first" if self.use_rules else "score_first",
        )

        # Map spans back to original text
        for pred in resolved:
            s, e = pred["start"], pred["end"]
            pred["start"] = char_map[s]
            pred["end"] = char_map[e]
            pred["text"] = text[pred["start"]:pred["end"]]

        return resolved

    def cleanup(self):
        del self._pipeline
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("[mmBERTWrapper] Cleaned up.")
