"""
Benchmark runner — replicates triet_15_5.ipynb workflow as a script.
Supports: run_benchmark, run_benchmark_by_language, full pipeline.
"""

import json
import os
import random
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import pandas as pd
from datasets import load_dataset
from huggingface_hub import login
from tqdm import tqdm

from experiments.config import (
    DATASETS,
    IOU_THRESHOLD,
    LABEL_DIR,
    LANGUAGE,
    MAX_SAMPLES,
    OUTPUT_DIR,
    PRED_DIR,
    RANDOM_SEED,
    THRESHOLD,
)


# ── Evaluator (inline version matching notebook) ─────────────────────────────

def _clean_str(s) -> str:
    return str(s).strip().lower() if s else ""


def _normalize_tag(tag) -> str:
    return str(tag).strip().upper() if tag else ""


def _span_iou(g_s: int, g_e: int, p_s: int, p_e: int) -> Tuple[float, float, float]:
    overlap = max(0, min(g_e, p_e) - max(g_s, p_s))
    g_len = max(1, g_e - g_s)
    p_len = max(1, p_e - p_s)
    union = g_len + p_len - overlap
    iou = overlap / union if union > 0 else 0.0
    return iou, overlap / g_len, overlap / p_len


def _is_match(g: Dict, p: Dict, iou_threshold: float) -> bool:
    if _normalize_tag(g.get("tag") or g.get("label")) != \
       _normalize_tag(p.get("tag") or p.get("label")):
        return False

    g_val = _clean_str(g.get("value") or g.get("text"))
    p_val = _clean_str(p.get("value") or p.get("text"))
    exact = bool(g_val) and (g_val == p_val or g_val in p_val or p_val in g_val)

    g_s, g_e = int(g.get("start", 0)), int(g.get("end", 0))
    p_s, p_e = int(p.get("start", 0)), int(p.get("end", 0))
    iou, ovlp_gt, ovlp_pred = _span_iou(g_s, g_e, p_s, p_e)

    return exact or iou >= iou_threshold or ovlp_gt >= iou_threshold or ovlp_pred >= iou_threshold


class BoundaryTolerantEvaluator:
    """Evaluator with boundary tolerance — exact match + IoU-based matching."""

    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold

    def count_example(
        self, gt_ents: List[Dict], pred_ents: List[Dict],
    ) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
        tp: Dict[str, int] = defaultdict(int)
        fp: Dict[str, int] = defaultdict(int)
        fn: Dict[str, int] = defaultdict(int)
        support: Dict[str, int] = defaultdict(int)

        norm_gt = [{**g, "tag": _normalize_tag(g.get("tag") or g.get("label"))} for g in gt_ents]
        norm_pred = [{**p, "tag": _normalize_tag(p.get("tag") or p.get("label"))} for p in pred_ents]

        for g in norm_gt:
            support[g["tag"]] += 1

        matched_pred: set = set()
        for g in norm_gt:
            best_p_i = -1
            for p_i, p in enumerate(norm_pred):
                if p_i in matched_pred:
                    continue
                if _is_match(g, p, self.iou_threshold):
                    best_p_i = p_i
                    break
            if best_p_i != -1:
                matched_pred.add(best_p_i)
                tp[g["tag"]] += 1
            else:
                fn[g["tag"]] += 1

        for p_i, p in enumerate(norm_pred):
            if p_i not in matched_pred:
                fp[p["tag"]] += 1

        return tp, fp, fn, support

    @staticmethod
    def accumulate(accum, tp, fp, fn, support):
        for tag, v in tp.items():      accum["tp"][tag] += v
        for tag, v in fp.items():      accum["fp"][tag] += v
        for tag, v in fn.items():      accum["fn"][tag] += v
        for tag, v in support.items(): accum["support"][tag] += v

    @staticmethod
    def new_accum():
        return {"tp": defaultdict(int), "fp": defaultdict(int),
                "fn": defaultdict(int), "support": defaultdict(int)}

    @staticmethod
    def compute_metrics(accum) -> Dict[str, float]:
        tp_d, fp_d, fn_d, sup_d = accum["tp"], accum["fp"], accum["fn"], accum["support"]
        tags = sorted(set(list(tp_d) + list(fp_d) + list(fn_d) + list(sup_d)))
        total_sup = sum(sup_d.values())

        w_p = w_r = w_f1 = 0.0
        for tag in tags:
            tp, fp, fn = tp_d[tag], fp_d[tag], fn_d[tag]
            sup = sup_d.get(tag, 0)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            w_p += p * sup
            w_r += r * sup
            w_f1 += f1 * sup

        micro_tp = sum(tp_d.values())
        micro_fp = sum(fp_d.values())
        micro_fn = sum(fn_d.values())
        micro_p = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
        micro_r = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
        micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

        return {
            "weighted_precision": w_p / total_sup if total_sup > 0 else 0.0,
            "weighted_recall": w_r / total_sup if total_sup > 0 else 0.0,
            "weighted_f1": w_f1 / total_sup if total_sup > 0 else 0.0,
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f1,
            "micro_tp": micro_tp,
            "micro_fp": micro_fp,
            "micro_fn": micro_fn,
        }

    @staticmethod
    def classification_report(accum) -> pd.DataFrame:
        tp_d, fp_d, fn_d, sup_d = accum["tp"], accum["fp"], accum["fn"], accum["support"]
        tags = sorted(set(list(tp_d) + list(fp_d) + list(fn_d) + list(sup_d)))
        rows = []
        for tag in tags:
            tp, fp, fn = tp_d[tag], fp_d[tag], fn_d[tag]
            sup = sup_d.get(tag, 0)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            rows.append({"label": tag, "precision": p, "recall": r,
                         "f1": f1, "support": sup, "tp": tp, "fp": fp, "fn": fn})
        return (pd.DataFrame(rows)
                .sort_values(["f1", "support"], ascending=[False, False])
                .reset_index(drop=True))


# ── Data loading helpers ──────────────────────────────────────────────────────

def safe_ds_name(ds_name: str) -> str:
    return ds_name.replace("/", "_")


def load_label_descriptions(ds_name: str) -> Dict[str, str]:
    path = os.path.join(LABEL_DIR, f"{safe_ds_name(ds_name)}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}


def ensure_label_description_template(ds_name: str, labels: List[str]) -> None:
    path = os.path.join(LABEL_DIR, f"{safe_ds_name(ds_name)}.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({label: "" for label in labels}, f, indent=2, ensure_ascii=False)
        print(f"Created template: {path}")
    else:
        print(f"Found: {path}")


def load_datasets_for_benchmark(
    dataset_names: List[str] = None,
    language: List[str] = None,
    max_samples: int = None,
    seed: int = None,
) -> Dict[str, object]:
    """Load and sample datasets — mirrors notebook cell logic."""
    dataset_names = dataset_names or DATASETS
    language = language or LANGUAGE
    max_samples = max_samples or MAX_SAMPLES
    seed = seed or RANDOM_SEED

    random.seed(seed)
    all_datasets = {}

    for ds_name in dataset_names:
        print(f"\nLoading {ds_name!r}...")
        ds = load_dataset(ds_name)

        if "validation" in ds:
            split = "validation"
        elif "test" in ds:
            split = "test"
        else:
            split = list(ds.keys())[0]
        full_split = ds[split]
        print(f"  Split={split!r} | Total samples={len(full_split)}")

        if language:
            lang_set = {l.lower() for l in language}
            full_split = full_split.filter(
                lambda x: str(x.get("language", "")).strip().lower() in lang_set
            )
            print(f"  After language filter {language}: {len(full_split)} samples")

        # Stratified sampling by language
        lang_indices: Dict[str, List[int]] = defaultdict(list)
        for i, row in enumerate(full_split):
            lang = str(row.get("language", "unknown")).strip().lower()
            lang_indices[lang].append(i)

        print(f"  Language distribution: { {l: len(idxs) for l, idxs in sorted(lang_indices.items())} }")

        if max_samples and max_samples < len(full_split):
            total = len(full_split)
            selected_indices = []
            remaining = max_samples

            langs_sorted = sorted(lang_indices.keys())
            for i, lang in enumerate(langs_sorted):
                idxs = lang_indices[lang]
                if i < len(langs_sorted) - 1:
                    quota = max(1, round(max_samples * len(idxs) / total))
                    quota = min(quota, len(idxs), remaining)
                else:
                    quota = min(remaining, len(idxs))
                sampled = random.sample(idxs, quota)
                selected_indices.extend(sampled)
                remaining -= quota

            random.shuffle(selected_indices)
            sampled_split = full_split.select(selected_indices)
            print(f"  Sampled {len(sampled_split)} / {len(full_split)} (stratified, seed={seed})")
        else:
            all_indices = list(range(len(full_split)))
            random.shuffle(all_indices)
            sampled_split = full_split.select(all_indices)
            print(f"  Using all {len(sampled_split)} samples (shuffled)")

        all_datasets[ds_name] = sampled_split

    return all_datasets


# ── Format converters ─────────────────────────────────────────────────────────

def _gt_to_eval_format(gt_entities: List[Dict], text: str) -> List[Dict]:
    result = []
    for ent in gt_entities:
        start = int(ent.get("start", 0))
        end = int(ent.get("end", 0))
        tag = ent.get("label") or ent.get("tag") or ""
        value = ent.get("value") or (text[start:end] if start < end else "")
        result.append({"tag": tag, "value": value, "start": start, "end": end})
    return result


def _pred_to_eval_format(pred_entities: List[Dict], text: str) -> List[Dict]:
    result = []
    for ent in pred_entities:
        start = int(ent.get("start", 0))
        end = int(ent.get("end", 0))
        tag = ent.get("label") or ent.get("tag") or ""
        value = ent.get("text") or ent.get("value") or (text[start:end] if start < end else "")
        score = ent.get("score")
        row = {"tag": tag, "value": value, "start": start, "end": end}
        if score is not None:
            try:
                row["score"] = round(float(score), 6)
            except (ValueError, TypeError):
                pass
        result.append(row)
    return result


def estimate_token_count(text: str) -> int:
    return max(1, len(text.split()))


# ── Benchmark functions ───────────────────────────────────────────────────────

def run_benchmark(
    model,
    dataset,
    labels: List[str],
    dataset_name: str,
    model_name: str,
    label_descriptions: Optional[Dict[str, str]] = None,
    max_samples: Optional[int] = None,
    iou_threshold: float = 0.5,
) -> Tuple[Dict, pd.DataFrame, Dict]:
    """
    Run benchmark and return:
      - metrics dict (weighted + micro)
      - df_report: classification report per class
      - export_json: predictions for file export
    """
    evaluator = BoundaryTolerantEvaluator(iou_threshold=iou_threshold)
    accum = BoundaryTolerantEvaluator.new_accum()

    n = min(len(dataset), max_samples) if max_samples else len(dataset)
    export_predictions = []
    total_time_ms = 0.0
    total_tokens = 0

    for idx in tqdm(range(n), desc=f"{model_name} | {dataset_name}"):
        row = dataset[idx]
        text = row["source_text"]
        gt_raw = row["privacy_mask"]
        gt_eval = _gt_to_eval_format(gt_raw, text)

        t0 = time.perf_counter()
        pred_raw = model.predict(
            text=text,
            labels=labels,
            label_descriptions=label_descriptions,
        )
        inf_ms = (time.perf_counter() - t0) * 1000.0

        total_time_ms += inf_ms
        total_tokens += estimate_token_count(text)

        pred_eval = _pred_to_eval_format(pred_raw, text)
        tp, fp, fn, support = evaluator.count_example(gt_eval, pred_eval)
        BoundaryTolerantEvaluator.accumulate(accum, tp, fp, fn, support)

        export_predictions.append({
            "sample_id": idx,
            "text": text,
            "ground_truth": gt_eval,
            "predictions": pred_eval,
            "num_gt": len(gt_eval),
            "num_pred": len(pred_eval),
            "inference_ms": round(inf_ms, 4),
        })

    metrics = BoundaryTolerantEvaluator.compute_metrics(accum)
    df_report = BoundaryTolerantEvaluator.classification_report(accum)

    metrics["time_per_sample_ms"] = round(total_time_ms / max(1, n), 4)
    metrics["time_per_token_ms"] = round(total_time_ms / max(1, total_tokens), 6)
    metrics["num_samples"] = n

    export_json = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "num_samples": n,
        "iou_threshold": iou_threshold,
        "dataset_tags": list(labels),
        "time_per_sample_ms": metrics["time_per_sample_ms"],
        "time_per_token_ms": metrics["time_per_token_ms"],
        "predictions": export_predictions,
    }

    return metrics, df_report, export_json


def run_benchmark_by_language(
    model,
    dataset,
    labels: List[str],
    dataset_name: str,
    model_name: str,
    label_descriptions: Optional[Dict[str, str]] = None,
    max_samples: Optional[int] = None,
    iou_threshold: float = 0.5,
) -> Tuple[Dict, pd.DataFrame, Dict, Dict[str, Dict], Dict[str, pd.DataFrame]]:
    """
    Run benchmark with per-language breakdown.

    Returns:
      - overall_metrics
      - df_report_overall
      - export_json
      - lang_metrics: {lang -> metrics dict}
      - lang_reports: {lang -> classification report DataFrame}
    """
    evaluator = BoundaryTolerantEvaluator(iou_threshold=iou_threshold)
    accum_overall = BoundaryTolerantEvaluator.new_accum()
    accum_by_lang: Dict[str, Dict] = {}

    n = min(len(dataset), max_samples) if max_samples else len(dataset)
    export_predictions = []
    total_time_ms = 0.0
    total_tokens = 0
    lang_time_ms: Dict[str, float] = defaultdict(float)
    lang_tokens: Dict[str, int] = defaultdict(int)
    lang_counts: Dict[str, int] = defaultdict(int)

    for idx in tqdm(range(n), desc=f"{model_name} | {dataset_name}"):
        row = dataset[idx]
        text = row["source_text"]
        lang = str(row.get("language") or "unknown").strip().lower()
        gt_raw = row["privacy_mask"]
        gt_eval = _gt_to_eval_format(gt_raw, text)

        t0 = time.perf_counter()
        pred_raw = model.predict(
            text=text,
            labels=labels,
            label_descriptions=label_descriptions,
        )
        inf_ms = (time.perf_counter() - t0) * 1000.0

        total_time_ms += inf_ms
        total_tokens += estimate_token_count(text)
        lang_time_ms[lang] += inf_ms
        lang_tokens[lang] += estimate_token_count(text)
        lang_counts[lang] += 1

        pred_eval = _pred_to_eval_format(pred_raw, text)
        tp, fp, fn, support = evaluator.count_example(gt_eval, pred_eval)

        BoundaryTolerantEvaluator.accumulate(accum_overall, tp, fp, fn, support)

        if lang not in accum_by_lang:
            accum_by_lang[lang] = BoundaryTolerantEvaluator.new_accum()
        BoundaryTolerantEvaluator.accumulate(accum_by_lang[lang], tp, fp, fn, support)

        export_predictions.append({
            "sample_id": idx,
            "language": lang,
            "text": text,
            "ground_truth": gt_eval,
            "predictions": pred_eval,
            "num_gt": len(gt_eval),
            "num_pred": len(pred_eval),
            "inference_ms": round(inf_ms, 4),
        })

    overall_metrics = BoundaryTolerantEvaluator.compute_metrics(accum_overall)
    df_report_overall = BoundaryTolerantEvaluator.classification_report(accum_overall)
    overall_metrics["time_per_sample_ms"] = round(total_time_ms / max(1, n), 4)
    overall_metrics["time_per_token_ms"] = round(total_time_ms / max(1, total_tokens), 6)
    overall_metrics["num_samples"] = n

    lang_metrics: Dict[str, Dict] = {}
    lang_reports: Dict[str, pd.DataFrame] = {}
    for lang, accum in accum_by_lang.items():
        m = BoundaryTolerantEvaluator.compute_metrics(accum)
        cnt = lang_counts[lang]
        m["time_per_sample_ms"] = round(lang_time_ms[lang] / max(1, cnt), 4)
        m["time_per_token_ms"] = round(lang_time_ms[lang] / max(1, lang_tokens[lang]), 6)
        m["num_samples"] = cnt
        lang_metrics[lang] = m
        lang_reports[lang] = BoundaryTolerantEvaluator.classification_report(accum)

    export_json = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "num_samples": n,
        "iou_threshold": iou_threshold,
        "dataset_tags": list(labels),
        "time_per_sample_ms": overall_metrics["time_per_sample_ms"],
        "time_per_token_ms": overall_metrics["time_per_token_ms"],
        "predictions": export_predictions,
    }

    return overall_metrics, df_report_overall, export_json, lang_metrics, lang_reports


def save_prediction_json(export_json: Dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_json, f, ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_full_benchmark(
    hf_token: Optional[str] = None,
    dataset_names: Optional[List[str]] = None,
    experiments: Optional[Dict] = None,
):
    """
    Full benchmark pipeline — equivalent to running the notebook end-to-end.
    """
    from experiments.config import get_experiments

    if hf_token:
        login(token=hf_token)

    if experiments is None:
        experiments = get_experiments()

    all_datasets = load_datasets_for_benchmark(dataset_names=dataset_names)

    # Get labels from privacy_mask
    dataset_labels: Dict[str, List[str]] = {}
    for ds_name, ds in all_datasets.items():
        labels = sorted({ent["label"] for row in ds for ent in row["privacy_mask"]})
        dataset_labels[ds_name] = labels
        ensure_label_description_template(ds_name, labels)
        print(f"{ds_name}: {len(labels)} labels")

    all_summary_rows = []
    all_lang_summary_rows = []

    for ds_name, ds in all_datasets.items():
        print("=" * 100)
        print(f"DATASET: {ds_name}  ({len(ds)} samples)")
        print("=" * 100)

        labels = dataset_labels[ds_name]
        label_desc = load_label_descriptions(ds_name)

        for exp_name, builder in experiments.items():
            print("-" * 80)
            print(f"Experiment: {exp_name}")

            model = builder()
            try:
                (
                    metrics, df_report, export_json,
                    lang_metrics, lang_reports,
                ) = run_benchmark_by_language(
                    model=model,
                    dataset=ds,
                    labels=labels,
                    dataset_name=ds_name,
                    model_name=exp_name,
                    label_descriptions=label_desc,
                    max_samples=None,
                    iou_threshold=IOU_THRESHOLD,
                )
            finally:
                model.cleanup()

            safe = safe_ds_name(ds_name)

            # Overall
            row = {"dataset": ds_name, "experiment": exp_name, **metrics}
            all_summary_rows.append(row)

            print(f"\n[OVERALL] wF1={metrics['weighted_f1']:.4f} "
                  f"wP={metrics['weighted_precision']:.4f} "
                  f"wR={metrics['weighted_recall']:.4f}")

            df_report.to_csv(
                os.path.join(OUTPUT_DIR, f"report__{safe}__{exp_name}.csv"),
                index=False, encoding="utf-8-sig",
            )
            save_prediction_json(
                export_json,
                os.path.join(PRED_DIR, f"predictions__{safe}__{exp_name}.json"),
            )

            # Per-language
            for lang in sorted(lang_metrics.keys()):
                lm = lang_metrics[lang]
                lang_row = {"dataset": ds_name, "experiment": exp_name, "language": lang, **lm}
                all_lang_summary_rows.append(lang_row)
                lang_reports[lang].to_csv(
                    os.path.join(OUTPUT_DIR, f"report__{safe}__{exp_name}__lang_{lang}.csv"),
                    index=False, encoding="utf-8-sig",
                )
                print(f"  [{lang.upper()}] wF1={lm['weighted_f1']:.4f} ({lm['num_samples']} samples)")

    # Save summaries
    summary_df = pd.DataFrame(all_summary_rows).sort_values(["dataset", "experiment"]).reset_index(drop=True)
    summary_path = os.path.join(OUTPUT_DIR, "summary_metrics.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved overall summary -> {summary_path}")

    if all_lang_summary_rows:
        lang_summary_df = pd.DataFrame(all_lang_summary_rows).sort_values(
            ["dataset", "experiment", "language"]).reset_index(drop=True)
        lang_summary_path = os.path.join(OUTPUT_DIR, "summary_metrics_by_language.csv")
        lang_summary_df.to_csv(lang_summary_path, index=False, encoding="utf-8-sig")
        print(f"Saved per-language summary -> {lang_summary_path}")

    return summary_df


if __name__ == "__main__":
    run_full_benchmark()
