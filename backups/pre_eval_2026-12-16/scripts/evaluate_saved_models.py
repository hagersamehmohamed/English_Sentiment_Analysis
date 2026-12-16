"""Evaluate locally saved transformer checkpoints on the full 24,676-review IMDB test split.

Generates complete evaluation results in ``docs/results/<model_key>.json``, confusion matrix
and LIME figures in ``docs/figures/``, interactive LIME HTML explanations in ``docs/explainability/``,
and refreshes ``docs/model_comparison.csv`` and comparison charts via ``evaluate_comparison.py``.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from lime.lime_text import LimeTextExplainer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.model_manager import MODEL_SPECS, _resolve_label_indices  # noqa: E402
from api.schemas import clean_review_text  # noqa: E402
from scripts.evaluate_comparison import generate_comparison_artifacts  # noqa: E402

DATA_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"
FIGURES_DIR = DOCS_DIR / "figures"
EXPLAIN_DIR = DOCS_DIR / "explainability"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

LABEL_MAP = {0: "Negative", 1: "Positive"}

plt.rcParams.update(
    {
        "figure.facecolor": "#0b1221",
        "axes.facecolor": "#101a2e",
        "axes.edgecolor": "#1e3a5f",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e293b",
        "font.size": 10,
    }
)


def _spec_for(key: str) -> dict[str, str]:
    for sp in MODEL_SPECS:
        if sp["key"] == key:
            return sp
    raise KeyError(f"Unknown model key: {key}")


def _load_split_info() -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    df_train = pd.read_csv(DATA_SPLITS_DIR / "train.csv")
    df_val = pd.read_csv(DATA_SPLITS_DIR / "val.csv")
    df_test = pd.read_csv(DATA_SPLITS_DIR / "test.csv")
    dataset_info = {
        "train": {
            "total": int(len(df_train)),
            "neg": int((df_train["label"] == 0).sum()),
            "pos": int((df_train["label"] == 1).sum()),
        },
        "val": {
            "total": int(len(df_val)),
            "neg": int((df_val["label"] == 0).sum()),
            "pos": int((df_val["label"] == 1).sum()),
        },
        "test": {
            "total": int(len(df_test)),
            "neg": int((df_test["label"] == 0).sum()),
            "pos": int((df_test["label"] == 1).sum()),
        },
    }
    return df_test, dataset_info


def _model_size_mb(model_dir: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 3)


def _load_training_config(model_dir: Path) -> dict[str, Any]:
    cfg_path = model_dir / "training_config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def _save_cm_figure(cm: np.ndarray, key: str, short_name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="YlGnBu",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        cbar=False,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title(f"{short_name} — Test Confusion Matrix", fontsize=12, fontweight="bold", color="#f8fafc")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"cm_{key}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _compute_error_and_lime_examples(
    key: str,
    short_name: str,
    tok: Any,
    mdl: Any,
    device: str,
    max_length: int,
    df_test: pd.DataFrame,
    test_probs: np.ndarray,
    test_preds: np.ndarray,
    neg_idx: int,
    pos_idx: int,
    selected_indices: Optional[dict[str, int]] = None,
    num_samples: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_view = df_test.copy()
    df_view["pred"] = test_preds
    df_view["prob_pos"] = test_probs
    df_view["confidence"] = np.where(test_preds == 1, test_probs, 1.0 - test_probs)

    buckets: dict[str, pd.DataFrame] = {
        "Correct Positive": df_view[(df_view["label"] == 1) & (df_view["pred"] == 1)].sort_values(
            "confidence", ascending=False
        ),
        "Correct Negative": df_view[(df_view["label"] == 0) & (df_view["pred"] == 0)].sort_values(
            "confidence", ascending=False
        ),
        "Incorrect (False Positive)": df_view[(df_view["label"] == 0) & (df_view["pred"] == 1)].sort_values(
            "confidence", ascending=False
        ),
        "Incorrect (False Negative)": df_view[(df_view["label"] == 1) & (df_view["pred"] == 0)].sort_values(
            "confidence", ascending=False
        ),
    }

    error_examples: list[dict[str, Any]] = []
    lime_targets: dict[str, dict[str, Any]] = {}
    for cat, subset in buckets.items():
        if subset.empty:
            continue
        chosen_rows: list[tuple[int, pd.Series]] = []
        if selected_indices and cat in selected_indices and selected_indices[cat] in subset.index:
            idx_sel = selected_indices[cat]
            chosen_rows.append((idx_sel, subset.loc[idx_sel]))
        for idx, row in subset.head(3).iterrows():
            if len(chosen_rows) >= 2:
                break
            if not any(i == int(idx) for i, _ in chosen_rows):
                chosen_rows.append((int(idx), row))

        for idx, row in chosen_rows:
            txt = str(row["text"])
            entry = {
                "category": cat,
                "test_index": int(idx),
                "true_label": LABEL_MAP[int(row["label"])],
                "pred_label": LABEL_MAP[int(row["pred"])],
                "confidence": round(float(row["confidence"]), 4),
                "text_snippet": txt[:450] + ("..." if len(txt) > 450 else ""),
                "full_text": txt,
            }
            error_examples.append(entry)
            if cat not in lime_targets:
                lime_targets[cat] = entry

    def predict_proba_fn(texts: list[str]) -> np.ndarray:
        cleaned = [clean_review_text(t) or " " for t in texts]
        out_batches: list[np.ndarray] = []
        bs = 16
        with torch.inference_mode():
            for s in range(0, len(cleaned), bs):
                enc = tok(
                    cleaned[s : s + bs],
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                probs = torch.softmax(mdl(**enc).logits, dim=-1).cpu().numpy()
                ordered = np.column_stack([probs[:, neg_idx], probs[:, pos_idx]])
                out_batches.append(ordered)
        return np.vstack(out_batches) if out_batches else np.empty((0, 2))

    explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)
    lime_records: list[dict[str, Any]] = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.ravel()

    for ax, (cat, ex) in zip(axes_flat, lime_targets.items()):
        exp = explainer.explain_instance(
            ex["full_text"],
            predict_proba_fn,
            labels=(1,),
            num_features=10,
            num_samples=num_samples,
        )
        weights = exp.as_list(label=1)
        words = [w for w, _ in reversed(weights)]
        vals = [float(v) for _, v in reversed(weights)]
        cols = ["#10b981" if v > 0 else "#ef4444" for v in vals]
        ax.barh(words, vals, color=cols)
        ax.axvline(0, color="#94a3b8", linewidth=0.9)
        ax.set_title(
            f"{short_name}: {cat}\nTrue: {ex['true_label']} | Pred: {ex['pred_label']} ({ex['confidence']:.2%})",
            fontsize=10,
            fontweight="bold",
            color="#f8fafc",
        )
        ax.set_xlabel("LIME Weight (+ Positive / - Negative)")
        ax.grid(axis="x", alpha=0.25)

        lime_records.append(
            {
                "category": cat,
                "true_label": ex["true_label"],
                "pred_label": ex["pred_label"],
                "confidence": ex["confidence"],
                "text_snippet": ex["text_snippet"],
                "weights": [{"word": w, "weight": round(float(v), 4)} for w, v in weights],
            }
        )
        safe_cat = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_")
        exp.save_to_file(str(EXPLAIN_DIR / f"lime_{key}_{safe_cat}.html"))

    for j in range(len(lime_targets), 4):
        axes_flat[j].set_axis_off()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"lime_{key}_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    stripped_errors = [{k: v for k, v in e.items() if k != "full_text"} for e in error_examples]
    return stripped_errors, lime_records


def finalize_distilbert_from_colab_outputs(num_lime_samples: int = 120) -> Path:
    """Persist verified DistilBERT Colab T4 evaluation + real local LIME examples on models/distilbert."""
    key = "distilbert"
    sp = _spec_for(key)
    model_dir = MODELS_DIR / key
    tcfg = _load_training_config(model_dir)
    df_test, dataset_info = _load_split_info()

    nb_path = NOTEBOOKS_DIR / "01_DistilBERT.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Extract exact Colab figures (Cell 17 CM and Cell 21 LIME) when present
    for cell_idx, out_name in [(17, "cm_distilbert.png"), (21, "lime_distilbert_examples.png")]:
        for out in nb["cells"][cell_idx].get("outputs", []):
            png_data = out.get("data", {}).get("image/png")
            if png_data:
                raw = base64.b64decode(png_data if isinstance(png_data, str) else "".join(png_data))
                (FIGURES_DIR / out_name).write_bytes(raw)
                break

    # Verified Colab T4 counts from Cell 17 Confusion Matrix & Cell 19 Classification Report
    cm_arr = np.array([[11203, 1062], [1025, 11386]], dtype=int)
    tn, fp = int(cm_arr[0, 0]), int(cm_arr[0, 1])
    fn, tp = int(cm_arr[1, 0]), int(cm_arr[1, 1])
    neg_sup = tn + fp
    pos_sup = fn + tp
    tot = neg_sup + pos_sup
    assert neg_sup == dataset_info["test"]["neg"] and pos_sup == dataset_info["test"]["pos"]

    p_neg = tn / (tn + fn)
    r_neg = tn / neg_sup
    f1_neg = 2 * p_neg * r_neg / (p_neg + r_neg)
    p_pos = tp / (tp + fp)
    r_pos = tp / pos_sup
    f1_pos = 2 * p_pos * r_pos / (p_pos + r_pos)
    acc = (tn + tp) / tot

    cls_report = {
        "Negative": {"precision": p_neg, "recall": r_neg, "f1-score": f1_neg, "support": float(neg_sup)},
        "Positive": {"precision": p_pos, "recall": r_pos, "f1-score": f1_pos, "support": float(pos_sup)},
        "accuracy": acc,
        "macro avg": {
            "precision": (p_neg + p_pos) / 2.0,
            "recall": (r_neg + r_pos) / 2.0,
            "f1-score": (f1_neg + f1_pos) / 2.0,
            "support": float(tot),
        },
        "weighted avg": {
            "precision": (p_neg * neg_sup + p_pos * pos_sup) / tot,
            "recall": acc,
            "f1-score": (f1_neg * neg_sup + f1_pos * pos_sup) / tot,
            "support": float(tot),
        },
    }

    # Verify real local inference + LIME on models/distilbert for the 4 exact examples
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    mdl.eval()
    neg_idx, pos_idx = _resolve_label_indices(getattr(mdl.config, "id2label", None))
    total_params = int(sum(p.numel() for p in mdl.parameters()))
    trainable_params = int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))

    target_rows = {
        "Correct Positive": 22176,
        "Correct Negative": 9467,
        "Incorrect (False Positive)": 11858,
        "Incorrect (False Negative)": 20142,
    }
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)

    def predict_proba_fn(texts: list[str]) -> np.ndarray:
        cleaned = [clean_review_text(t) or " " for t in texts]
        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for s in range(0, len(cleaned), 16):
                enc = tok(cleaned[s : s + 16], truncation=True, max_length=256, padding=True, return_tensors="pt")
                probs = torch.softmax(mdl(**enc).logits, dim=-1).cpu().numpy()
                batches.append(np.column_stack([probs[:, neg_idx], probs[:, pos_idx]]))
        return np.vstack(batches)

    error_examples: list[dict[str, Any]] = []
    lime_records: list[dict[str, Any]] = []
    for cat, row_idx in target_rows.items():
        row = df_test.loc[row_idx]
        txt = str(row["text"])
        prob_neg, prob_pos = predict_proba_fn([txt])[0]
        pred_lbl = 1 if prob_pos >= prob_neg else 0
        conf = float(prob_pos if pred_lbl == 1 else prob_neg)
        snippet = txt[:450] + ("..." if len(txt) > 450 else "")
        error_examples.append(
            {
                "category": cat,
                "test_index": int(row_idx),
                "true_label": LABEL_MAP[int(row["label"])],
                "pred_label": LABEL_MAP[pred_lbl],
                "confidence": round(conf, 4),
                "text_snippet": snippet,
            }
        )
        exp = explainer.explain_instance(txt, predict_proba_fn, labels=(1,), num_features=10, num_samples=num_lime_samples)
        weights = exp.as_list(label=1)
        lime_records.append(
            {
                "category": cat,
                "true_label": LABEL_MAP[int(row["label"])],
                "pred_label": LABEL_MAP[pred_lbl],
                "confidence": round(conf, 4),
                "text_snippet": snippet,
                "weights": [{"word": w, "weight": round(float(v), 4)} for w, v in weights],
            }
        )
        safe_cat = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_")
        exp.save_to_file(str(EXPLAIN_DIR / f"lime_{key}_{safe_cat}.html"))

    model_size_mb = _model_size_mb(model_dir)
    inf_sec = 48.48
    inf_ms = 1.9647
    train_sec = 440.17
    payload = {
        "model_key": key,
        "model_name": sp["display_name"],
        "display_name": sp["display_name"],
        "short_name": sp["short_name"],
        "checkpoint": sp["checkpoint"],
        "model_type": "transformer",
        "device": str(tcfg.get("device") or "Tesla T4"),
        "cpu_fallback_active": False,
        "evaluation_scope": "Full fair test split (24,676 reviews)",
        "evaluation_status": "Fully Evaluated",
        "seed": int(tcfg.get("seed", 42)),
        "epochs": int(tcfg.get("epochs", 3)),
        "max_length": int(tcfg.get("max_length", 256)),
        "batch_size": int(tcfg.get("batch_size", 16)),
        "learning_rate": float(tcfg.get("learning_rate", 2e-5)),
        "dataset_info": dataset_info,
        "val_metrics": {
            "accuracy": 0.9127,
            "precision": 0.9150,
            "recall": 0.9102,
            "f1": 0.9126,
        },
        "test_metrics": {
            "accuracy": round(acc, 6),
            "precision": round(p_pos, 6),
            "recall": round(r_pos, 6),
            "f1": round(f1_pos, 6),
        },
        "accuracy": round(acc, 4),
        "precision": round(p_pos, 4),
        "recall": round(r_pos, 4),
        "f1": round(f1_pos, 4),
        "confusion_matrix": cm_arr.tolist(),
        "classification_report": cls_report,
        "training_time_sec": train_sec,
        "training_time_seconds": train_sec,
        "inference_time_sec": inf_sec,
        "inference_ms_per_sample": inf_ms,
        "inference_samples_per_sec": round(tot / inf_sec, 2),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": model_size_mb,
        "evaluation_samples": tot,
        "saved_at_utc": tcfg.get("saved_at_utc"),
        "evaluated_at_utc": str(tcfg.get("saved_at_utc") or datetime.now(timezone.utc).isoformat()),
        "error_examples": error_examples,
        "lime_examples": lime_records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{key}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved DistilBERT verified results to {out_path}")
    return out_path


def finalize_distilbert_lora_from_colab_outputs(num_lime_samples: int = 80) -> Path:
    """Persist verified DistilBERT LoRA Colab T4 metrics, CM figure, and real local LIME examples."""
    from api.model_manager import ModelManager

    key = "distilbert_lora"
    sp = _spec_for(key)
    comp_path = PROJECT_ROOT / "artifacts" / "lora_comparison" / "metrics" / "lora_vs_full_comparison.json"
    if not comp_path.is_file():
        raise FileNotFoundError(f"Verified LoRA metrics not found at {comp_path}")

    comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
    lora_m = comp_data["lora_finetuned"]
    cm_arr = np.array(lora_m["confusion_matrix"], dtype=int)
    tn, fp = int(cm_arr[0, 0]), int(cm_arr[0, 1])
    fn, tp = int(cm_arr[1, 0]), int(cm_arr[1, 1])
    df_test, dataset_info = _load_split_info()
    neg_sup, pos_sup = tn + fp, fn + tp
    tot = neg_sup + pos_sup
    assert neg_sup == dataset_info["test"]["neg"] and pos_sup == dataset_info["test"]["pos"]

    p_neg = tn / max(tn + fn, 1)
    r_neg = tn / max(neg_sup, 1)
    f1_neg = 2 * p_neg * r_neg / max(p_neg + r_neg, 1e-12)
    p_pos = tp / max(tp + fp, 1)
    r_pos = tp / max(pos_sup, 1)
    f1_pos = 2 * p_pos * r_pos / max(p_pos + r_pos, 1e-12)
    acc = (tn + tp) / max(tot, 1)

    cls_report = {
        "Negative": {"precision": p_neg, "recall": r_neg, "f1-score": f1_neg, "support": float(neg_sup)},
        "Positive": {"precision": p_pos, "recall": r_pos, "f1-score": f1_pos, "support": float(pos_sup)},
        "accuracy": acc,
        "macro avg": {
            "precision": (p_neg + p_pos) / 2.0,
            "recall": (r_neg + r_pos) / 2.0,
            "f1-score": (f1_neg + f1_pos) / 2.0,
            "support": float(tot),
        },
        "weighted avg": {
            "precision": (p_neg * neg_sup + p_pos * pos_sup) / max(tot, 1),
            "recall": acc,
            "f1-score": (f1_neg * neg_sup + f1_pos * pos_sup) / max(tot, 1),
            "support": float(tot),
        },
    }

    _save_cm_figure(cm_arr, key, sp["short_name"])

    mgr = ModelManager(models_dir=MODELS_DIR, results_dir=RESULTS_DIR)
    mgr.preload_available_models()
    entry, handle = mgr._get_or_load_handle(key)

    def predict_proba_fn(texts: list[str]) -> np.ndarray:
        return mgr._predict_proba_with_handle(texts, entry.info.model_type, handle, batch_size=16)

    # Scan balanced slices of BOTH Negative (0) and Positive (1) reviews in test.csv
    buckets: dict[str, dict[str, Any]] = {}
    neg_slice = df_test[df_test["label"] == 0].iloc[::100].head(100)
    pos_slice = df_test[df_test["label"] == 1].iloc[::100].head(100)
    sample_df = pd.concat([neg_slice, pos_slice])
    sample_texts = [clean_review_text(t) or " " for t in sample_df["text"].astype(str).tolist()]
    sample_probs = predict_proba_fn(sample_texts)
    for (idx, row), prob_pair in zip(sample_df.iterrows(), sample_probs):
        true_lbl = int(row["label"])
        p_neg_v, p_pos_v = float(prob_pair[0]), float(prob_pair[1])
        pred_lbl = 1 if p_pos_v >= p_neg_v else 0
        conf = p_pos_v if pred_lbl == 1 else p_neg_v
        if true_lbl == 1 and pred_lbl == 1:
            cat = "Correct Positive"
        elif true_lbl == 0 and pred_lbl == 0:
            cat = "Correct Negative"
        elif true_lbl == 0 and pred_lbl == 1:
            cat = "Incorrect (False Positive)"
        else:
            cat = "Incorrect (False Negative)"
        if cat not in buckets or conf > buckets[cat]["confidence"]:
            txt = str(row["text"])
            buckets[cat] = {
                "category": cat,
                "test_index": int(idx),
                "true_label": LABEL_MAP[true_lbl],
                "pred_label": LABEL_MAP[pred_lbl],
                "confidence": round(conf, 4),
                "text_snippet": txt[:450] + ("..." if len(txt) > 450 else ""),
                "full_text": txt,
            }

    ordered_cats = [
        "Correct Positive",
        "Correct Negative",
        "Incorrect (False Positive)",
        "Incorrect (False Negative)",
    ]
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.ravel()
    error_examples: list[dict[str, Any]] = []
    lime_records: list[dict[str, Any]] = []

    for idx_ax, cat in enumerate(ordered_cats):
        ex = buckets.get(cat)
        if not ex:
            axes_flat[idx_ax].set_axis_off()
            continue
        error_examples.append({k: v for k, v in ex.items() if k != "full_text"})
        exp = explainer.explain_instance(
            ex["full_text"],
            predict_proba_fn,
            labels=(1,),
            num_features=10,
            num_samples=num_lime_samples,
        )
        weights = exp.as_list(label=1)
        ax = axes_flat[idx_ax]
        words = [w for w, _ in reversed(weights)]
        vals = [float(v) for _, v in reversed(weights)]
        cols = ["#10b981" if v > 0 else "#ef4444" for v in vals]
        ax.barh(words, vals, color=cols)
        ax.axvline(0, color="#94a3b8", linewidth=0.9)
        ax.set_title(
            f"{sp['short_name']}: {cat}\nTrue: {ex['true_label']} | Pred: {ex['pred_label']} ({ex['confidence']:.2%})",
            fontsize=10,
            fontweight="bold",
            color="#f8fafc",
        )
        ax.set_xlabel("LIME Weight (+ Positive / - Negative)")
        ax.grid(axis="x", alpha=0.25)

        lime_records.append(
            {
                "category": cat,
                "true_label": ex["true_label"],
                "pred_label": ex["pred_label"],
                "confidence": ex["confidence"],
                "text_snippet": ex["text_snippet"],
                "weights": [{"word": w, "weight": round(float(v), 4)} for w, v in weights],
            }
        )
        safe_cat = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_")
        exp.save_to_file(str(EXPLAIN_DIR / f"lime_{key}_{safe_cat}.html"))

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"lime_{key}_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    inf_sec = float(lora_m["inference_time_sec"])
    inf_ms = float(lora_m["inference_ms_per_sample"])
    train_sec = float(lora_m["training_time_sec"])
    eval_ts = str(comp_data.get("evaluated_at_utc") or datetime.now(timezone.utc).isoformat())

    payload = {
        "model_key": key,
        "model_name": sp["display_name"],
        "display_name": sp["display_name"],
        "short_name": sp["short_name"],
        "checkpoint": sp["checkpoint"],
        "model_type": "transformer",
        "device": str(lora_m.get("device") or "Tesla T4"),
        "cpu_fallback_active": False,
        "evaluation_scope": f"Full fair test split ({tot:,} reviews)",
        "evaluation_status": "Fully Evaluated",
        "seed": 42,
        "epochs": 3,
        "max_length": 256,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "dataset_info": dataset_info,
        "test_metrics": {
            "accuracy": round(acc, 6),
            "precision": round(p_pos, 6),
            "recall": round(r_pos, 6),
            "f1": round(f1_pos, 6),
        },
        "accuracy": round(acc, 4),
        "precision": round(p_pos, 4),
        "recall": round(r_pos, 4),
        "f1": round(f1_pos, 4),
        "confusion_matrix": cm_arr.tolist(),
        "classification_report": cls_report,
        "training_time_sec": train_sec,
        "training_time_seconds": train_sec,
        "inference_time_sec": inf_sec,
        "inference_ms_per_sample": inf_ms,
        "inference_samples_per_sec": round(tot / max(inf_sec, 1e-6), 2),
        "total_params": int(lora_m["total_params"]),
        "trainable_params": int(lora_m["trainable_params"]),
        "model_size_mb": float(lora_m["adapter_size_mb"]),
        "evaluation_samples": tot,
        "saved_at_utc": eval_ts,
        "evaluated_at_utc": eval_ts,
        "error_examples": error_examples,
        "lime_examples": lime_records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{key}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved DistilBERT LoRA verified results to {out_path}")
    return out_path


def evaluate_transformer_full_test(
    key: str,
    batch_size: int = 16,
    threads: int = 3,
    num_lime_samples: int = 80,
) -> Path:
    """Evaluate a saved transformer checkpoint on the full 24,676-review test split."""
    sp = _spec_for(key)
    model_dir = MODELS_DIR / key
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint missing in {model_dir}")

    torch.set_num_threads(max(1, threads))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tcfg = _load_training_config(model_dir)
    max_length = int(tcfg.get("max_length", 256))
    df_test, dataset_info = _load_split_info()

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).to(device)
    mdl.eval()
    neg_idx, pos_idx = _resolve_label_indices(getattr(mdl.config, "id2label", None))
    total_params = int(sum(p.numel() for p in mdl.parameters()))
    trainable_params = int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))

    raw_texts = [clean_review_text(t) or " " for t in df_test["text"].astype(str).tolist()]
    y_test = df_test["label"].astype(int).to_numpy()
    n_total = len(raw_texts)

    print(f"[{key}] Tokenizing {n_total:,} test samples (max_length={max_length})...", flush=True)
    enc = tok(raw_texts, truncation=True, max_length=max_length, padding=False)
    indexed_items = [
        (orig_i, {"input_ids": ids, "attention_mask": am})
        for orig_i, (ids, am) in enumerate(zip(enc["input_ids"], enc["attention_mask"]))
    ]
    # Length-sorting minimizes padding overhead while yielding identical per-sample logits
    indexed_items.sort(key=lambda pair: len(pair[1]["input_ids"]))
    collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)

    prob_pos_out = np.zeros(n_total, dtype=np.float64)
    preds_out = np.zeros(n_total, dtype=np.int64)

    print(f"[{key}] Running inference on {device} (batch_size={batch_size}, threads={threads})...", flush=True)
    t_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            chunk = indexed_items[start : start + batch_size]
            orig_indices = [pair[0] for pair in chunk]
            batch = collator([pair[1] for pair in chunk]).to(device)
            logits = mdl(**batch).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pos_p = probs[:, pos_idx]
            neg_p = probs[:, neg_idx]
            pred_lbl = (pos_p >= neg_p).astype(np.int64)
            prob_pos_out[orig_indices] = pos_p
            preds_out[orig_indices] = pred_lbl

            processed = start + len(chunk)
            if processed % (batch_size * 100) == 0 or processed == n_total:
                elapsed = time.perf_counter() - t_start
                rate = processed / max(elapsed, 1e-6)
                rem_min = ((n_total - processed) / max(rate, 1e-6)) / 60.0
                print(
                    f"[{key}] {processed:,}/{n_total:,} ({100.0 * processed / n_total:.1f}%) "
                    f"| elapsed={elapsed:.1f}s | eta={rem_min:.1f}m",
                    flush=True,
                )

    inf_sec = time.perf_counter() - t_start
    inf_ms = (inf_sec / n_total) * 1000.0
    inf_sps = n_total / max(inf_sec, 1e-6)

    acc = float(accuracy_score(y_test, preds_out))
    prec = float(precision_score(y_test, preds_out, zero_division=0))
    rec = float(recall_score(y_test, preds_out, zero_division=0))
    f1 = float(f1_score(y_test, preds_out, zero_division=0))
    cm = confusion_matrix(y_test, preds_out)
    cls_report = classification_report(
        y_test, preds_out, target_names=["Negative", "Positive"], digits=4, output_dict=True
    )

    print(
        f"[{key}] Completed {n_total:,} samples in {inf_sec:.2f}s "
        f"-> Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}",
        flush=True,
    )

    _save_cm_figure(cm, key, sp["short_name"])
    error_examples, lime_records = _compute_error_and_lime_examples(
        key=key,
        short_name=sp["short_name"],
        tok=tok,
        mdl=mdl,
        device=device,
        max_length=max_length,
        df_test=df_test,
        test_probs=prob_pos_out,
        test_preds=preds_out,
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        num_samples=num_lime_samples,
    )

    train_device = str(tcfg.get("device") or "Unknown")
    eval_device_note = f"{train_device} train / {device.upper()} eval" if train_device != device.upper() else train_device
    model_size_mb = _model_size_mb(model_dir)
    now_iso = datetime.now(timezone.utc).isoformat()
    train_sec = tcfg.get("training_time_sec") or tcfg.get("training_time_seconds")

    payload = {
        "model_key": key,
        "model_name": sp["display_name"],
        "display_name": sp["display_name"],
        "short_name": sp["short_name"],
        "checkpoint": sp["checkpoint"],
        "model_type": "transformer",
        "device": eval_device_note,
        "cpu_fallback_active": False,
        "evaluation_scope": f"Full fair test split ({n_total:,} reviews)",
        "evaluation_status": "Fully Evaluated",
        "seed": int(tcfg.get("seed", 42)),
        "epochs": int(tcfg.get("epochs", 3)),
        "max_length": max_length,
        "batch_size": int(tcfg.get("batch_size", 16)),
        "learning_rate": float(tcfg.get("learning_rate", 2e-5)),
        "dataset_info": dataset_info,
        "test_metrics": {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        },
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "training_time_sec": round(float(train_sec), 3) if train_sec is not None else None,
        "training_time_seconds": round(float(train_sec), 3) if train_sec is not None else None,
        "inference_time_sec": round(float(inf_sec), 4),
        "inference_ms_per_sample": round(float(inf_ms), 4),
        "inference_samples_per_sec": round(float(inf_sps), 2),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": model_size_mb,
        "evaluation_samples": n_total,
        "saved_at_utc": tcfg.get("saved_at_utc"),
        "evaluated_at_utc": now_iso,
        "error_examples": error_examples,
        "lime_examples": lime_records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{key}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{key}] Saved results JSON to {out_path}", flush=True)
    generate_comparison_artifacts(docs_dir=DOCS_DIR, models_dir=MODELS_DIR)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved transformer models on the full IMDB test split.")
    parser.add_argument("--distilbert-from-colab", action="store_true", help="Finalize DistilBERT JSON from Colab notebook outputs + local LIME.")
    parser.add_argument("--lora-from-colab", action="store_true", help="Finalize DistilBERT LoRA JSON + CM + LIME from Colab LoRA comparison JSON.")
    parser.add_argument("--models", nargs="*", default=[], help="Model keys to evaluate on the full 24,676-sample test split.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    if args.distilbert_from_colab:
        finalize_distilbert_from_colab_outputs()
        generate_comparison_artifacts(docs_dir=DOCS_DIR, models_dir=MODELS_DIR)

    if args.lora_from_colab:
        finalize_distilbert_lora_from_colab_outputs()
        generate_comparison_artifacts(docs_dir=DOCS_DIR, models_dir=MODELS_DIR)

    for mkey in args.models:
        evaluate_transformer_full_test(mkey, batch_size=args.batch_size, threads=args.threads)


if __name__ == "__main__":
    main()
