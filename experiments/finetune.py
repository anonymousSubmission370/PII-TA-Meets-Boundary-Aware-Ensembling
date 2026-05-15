"""
Fine-tuning pipeline for GLiNER2 — replicates triet_15_5_finetune.ipynb as a script.
"""

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, login, upload_folder
from tqdm.auto import tqdm

from experiments.config import FINETUNE_CONFIG, PII_LABEL_DESCRIPTIONS


# ── Label mappings ────────────────────────────────────────────────────────────

LABEL_MAPPINGS = {}


def parse_mask(mask_data) -> list:
    if isinstance(mask_data, str):
        try:
            return json.loads(mask_data)
        except Exception:
            try:
                import ast
                return ast.literal_eval(mask_data)
            except Exception:
                return []
    return mask_data if isinstance(mask_data, list) else []


def normalize_label(label: str) -> str:
    label = str(label or "").upper().strip()
    return LABEL_MAPPINGS.get(label, label)


def dedupe_spans(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set = set()
    out = []
    for item in sorted(spans, key=lambda x: (x["start"], x["end"], x["label"], x["text"])):
        key = (item["start"], item["end"], item["label"], item["text"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def normalize_record(example: Dict[str, Any]) -> Dict[str, Any]:
    text = str(example.get("source_text", "") or "")
    raw_masks = parse_mask(example.get("privacy_mask", []))

    spans = []
    for m in raw_masks:
        try:
            start = int(m.get("start"))
            end = int(m.get("end"))
        except Exception:
            continue
        if start < 0 or end <= start or end > len(text):
            continue
        label = normalize_label(m.get("label"))
        if not label:
            continue
        spans.append({
            "start": start,
            "end": end,
            "label": label,
            "text": m.get("value"),
        })

    spans = sorted(spans, key=lambda x: (x["start"], x["end"], x["label"]))
    return {"text": text, "language": "en", "spans": dedupe_spans(spans)}


def spans_to_entities(spans: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    entities: Dict[str, List[str]] = defaultdict(list)
    for s in spans:
        entities[s["label"]].append(s["text"])
    return dict(entities)


def to_input_example(record: Dict[str, Any], use_label_descriptions: bool = True):
    from gliner2.training.data import InputExample

    text = record["text"]
    spans = record["spans"]
    entities = spans_to_entities(spans)

    full_entities = {label: entities.get(label, []) for label in PII_LABEL_DESCRIPTIONS}

    kwargs: Dict[str, Any] = {"text": text, "entities": full_entities}
    if use_label_descriptions:
        kwargs["entity_descriptions"] = PII_LABEL_DESCRIPTIONS

    return InputExample(**kwargs)


def is_valid_example(ex) -> bool:
    text = getattr(ex, "text", None)
    return isinstance(text, str) and text.strip() != ""


# ── Training ──────────────────────────────────────────────────────────────────

def run_finetune(
    hf_token: Optional[str] = None,
    base_model: Optional[str] = None,
    dataset_id: Optional[str] = None,
    language: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    hf_repo_id: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    use_label_descriptions: Optional[bool] = None,
    new_max_width: Optional[int] = None,
    total_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    checkpoint_name: Optional[str] = None,
):
    """
    Full fine-tuning pipeline for GLiNER2 — mirrors the finetune notebook.
    """
    from gliner2 import GLiNER2
    from gliner2.training.data import TrainingDataset
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig
    from gliner2.processor import WhitespaceTokenSplitter

    # Resolve config
    cfg = FINETUNE_CONFIG
    hf_token = hf_token or cfg["HF_TOKEN"]
    base_model = base_model or cfg["BASE_MODEL"]
    dataset_id = dataset_id or cfg["DATASET_ID"]
    language = language or cfg["LANGUAGE"]
    output_dir = output_dir or cfg["OUTPUT_DIR"]
    hf_repo_id = hf_repo_id or f"{cfg['HF_USERNAME']}/{cfg['REPO_NAME']}"
    max_train_samples = max_train_samples or cfg["MAX_TRAIN_SAMPLES"]
    max_val_samples = max_val_samples or cfg["MAX_VAL_SAMPLES"]
    use_label_descriptions = use_label_descriptions if use_label_descriptions is not None else cfg["USE_LABEL_DESCRIPTIONS"]
    new_max_width = new_max_width or cfg["NEW_MAX_WIDTH"]
    total_epochs = total_epochs or cfg["TOTAL_EPOCHS"]
    batch_size = batch_size or cfg["BATCH_SIZE"]
    checkpoint_name = checkpoint_name if checkpoint_name is not None else cfg["CHECKPOINT_NAME"]

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Login
    if hf_token:
        login(token=hf_token)
        print("Logged in to Hugging Face")

    api = HfApi()
    api.create_repo(repo_id=hf_repo_id, repo_type="model", exist_ok=True)
    print(f"Repo ready: {hf_repo_id}")

    # ── Patch tokenizer ───────────────────────────────────────────────────
    _IMPROVED_PATTERN = re.compile(
        r"""(?:https?://[^\s]+|www\.[^\s]+)
        |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
        |@[a-z0-9_]+
        |(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}
        |(?:[0-9a-f]{1,4}:){1,7}:
        |:(?::[0-9a-f]{1,4}){1,7}
        |[a-z0-9_-]{10,}\.[a-z0-9_-]{10,}\.[a-z0-9_-]{10,}
        |\w+(?:[-_]\w+)*
        |\S""",
        re.VERBOSE | re.IGNORECASE,
    )
    WhitespaceTokenSplitter._PATTERN = _IMPROVED_PATTERN

    # ── Load data ─────────────────────────────────────────────────────────
    print(f"\nLoading dataset: {dataset_id}")
    ds = load_dataset(dataset_id)

    for split_name in list(ds.keys()):
        ds[split_name] = ds[split_name].filter(
            lambda x: x.get("language", "").lower() in language
        )
        print(f"  {split_name}: {len(ds[split_name])} samples")

    if "train" in ds and "validation" in ds:
        train_ds = ds["train"]
        val_ds = ds["validation"]
    else:
        full = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
        splits = full.train_test_split(test_size=0.0001, seed=42, shuffle=True)
        train_ds = splits["train"]
        val_ds = splits["test"]

    train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    val_ds = val_ds.select(range(min(max_val_samples, len(val_ds))))
    print(f"Train: {len(train_ds)}")
    print(f"Val:   {len(val_ds)}")

    # ── Normalize & build examples ────────────────────────────────────────
    print("\nNormalizing records...")
    train_records = [normalize_record(x) for x in tqdm(train_ds, desc="normalize train")]
    val_records = [normalize_record(x) for x in tqdm(val_ds, desc="normalize val")]

    train_examples = [
        ex for ex in (to_input_example(x, use_label_descriptions) for x in train_records)
        if is_valid_example(ex)
    ]
    val_examples = [
        ex for ex in (to_input_example(x, use_label_descriptions) for x in val_records)
        if is_valid_example(ex)
    ]
    print(f"Train examples: {len(train_examples)}")
    print(f"Val examples:   {len(val_examples)}")

    # ── Build training dataset ────────────────────────────────────────────
    train_dataset = TrainingDataset(train_examples)
    train_dataset.validate(raise_on_error=True)
    train_dataset.print_stats()

    train_data, val_data, _ = train_dataset.split(
        train_ratio=0.9,
        val_ratio=0.1,
        test_ratio=0,
        shuffle=True,
        seed=42,
    )

    # ── Find checkpoint to resume ─────────────────────────────────────────
    def find_checkpoint(out_dir: str, name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        path = Path(out_dir) / name
        if path.exists():
            print(f"Checkpoint found: {path}")
            return str(path)
        print(f"Checkpoint '{name}' not found — training from scratch.")
        return None

    def epochs_already_done(out_dir: str) -> int:
        log_path = Path(out_dir) / "training_log.json"
        if log_path.exists():
            try:
                with open(log_path) as f:
                    log = json.load(f)
                epochs = int(log.get("epochs_completed", 0))
                if epochs:
                    return epochs
            except Exception:
                pass
        epoch_nums = [
            int(m.group(1))
            for d in Path(out_dir).iterdir()
            if (m := re.match(r"checkpoint-epoch-(\d+)", d.name))
        ] if Path(out_dir).exists() else []
        return max(epoch_nums) if epoch_nums else 0

    checkpoint_path = find_checkpoint(output_dir, checkpoint_name)

    # ── Load model ────────────────────────────────────────────────────────
    if checkpoint_path:
        epochs_done = epochs_already_done(output_dir)
        remaining = max(1, total_epochs - epochs_done)
        print(f"Resuming — {remaining} epochs remaining ({epochs_done}/{total_epochs} done)")
        model = GLiNER2.from_pretrained(checkpoint_path)
    else:
        epochs_done = 0
        remaining = total_epochs
        print(f"Training from scratch — {remaining} epochs")
        model = GLiNER2.from_pretrained(base_model)

    model.config.max_width = new_max_width
    model.max_width = new_max_width
    model.span_rep.span_rep_layer.max_width = new_max_width
    print(f"max_width = {model.max_width}")

    # ── Training config ───────────────────────────────────────────────────
    training_config = TrainingConfig(
        output_dir=output_dir,
        experiment_name="gliner2",
        num_epochs=total_epochs,
        max_steps=-1,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        gradient_accumulation_steps=1,
        encoder_lr=1e-5,
        task_lr=5e-4,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        scheduler_type="linear",
        warmup_ratio=0.1,
        warmup_steps=0,
        num_cycles=0.5,
        fp16=True,
        bf16=False,
        eval_strategy="steps",
        eval_steps=5000,
        save_total_limit=10,
        save_best=True,
        metric_for_best="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        logging_first_step=True,
        report_to_wandb=False,
        early_stopping=False,
        early_stopping_patience=3,
        early_stopping_threshold=0.0,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        seed=42,
        deterministic=False,
        validate_data=True,
        use_lora=False,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        lora_target_modules=["encoder", "span_rep", "classifier", "count_embed", "count_pred"],
        save_adapter_only=True,
    )

    # ── Train ─────────────────────────────────────────────────────────────
    trainer = GLiNER2Trainer(model, training_config)
    results = trainer.train(train_data=train_data, eval_data=val_data)

    if results:
        print(f"\nTraining complete!")
        print(f"Best val loss : {results['best_metric']:.4f}")
        print(f"Total steps   : {results['total_steps']}")
        print(f"Training time : {results['total_time_seconds'] / 60:.1f} min")

    # ── Upload to Hub ─────────────────────────────────────────────────────
    print(f"\nUploading to {hf_repo_id}...")
    upload_folder(
        repo_id=hf_repo_id,
        folder_path=output_dir,
        repo_type="model",
        commit_message="Upload fine-tuned GLiNER2",
    )
    print(f"Done! https://huggingface.co/{hf_repo_id}")

    return results


if __name__ == "__main__":
    run_finetune()
