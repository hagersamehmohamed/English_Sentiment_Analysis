"""Generate verified supplemental evaluation visuals (CM, ROC, PR, LIME, and DistilBERT training curves).

Strictly preserves ``docs/results/*.json`` and ``data/splits/*.csv`` untouched:
- Uses ``24,676``-sample verified outputs where complete (``tfidf_logreg``, ``distilbert``,
  ``electra``, ``distilbert_lora``, and ``distilbert_full_ft``).
- Evaluates locally saved weights (``bert``, ``roberta``, ``albert``, ``minilm`` + ROC/PR probes
  for ``distilbert``, ``electra``, ``distilbert_lora``, ``distilbert_full_ft``) on a fixed
  deterministic ``250``-review stratified slice of ``data/splits/test.csv`` (``SEED=42``), storing
  outputs separately under ``artifacts/supplemental_eval/`` with explicit provenance metadata.
- Renders clearly labeled illustrative placeholder templates (with zero fabricated metrics) under
  ``artifacts/illustrative_visuals/`` for models lacking local weights (``deberta``).
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.model_manager import MODEL_SPECS, ModelManager, _resolve_label_indices  # noqa: E402
from api.schemas import clean_review_text  # noqa: E402

DATA_TEST_PATH = PROJECT_ROOT / "data" / "splits" / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_RESULTS_DIR = DOCS_DIR / "results"
DOCS_FIGURES_DIR = DOCS_DIR / "figures"
LORA_DIR = PROJECT_ROOT / "artifacts" / "lora_comparison"

SUPP_DIR = PROJECT_ROOT / "artifacts" / "supplemental_eval"
SUPP_FIG_DIR = SUPP_DIR / "figures"
ILLUST_DIR = PROJECT_ROOT / "artifacts" / "illustrative_visuals"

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


def _spec_lookup() -> dict[str, dict[str, str]]:
    specs = {s["key"]: dict(s) for s in MODEL_SPECS}
    specs["distilbert_full_ft"] = {
        "key": "distilbert_full_ft",
        "display_name": "DistilBERT Full Fine-Tuning (08 Bonus)",
        "short_name": "DistilBERT Full FT",
        "checkpoint": "distilbert-base-uncased",
        "notebook": "notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb",
        "model_type": "transformer",
    }
    return specs


def _save_cm_png(cm: np.ndarray, out_path: Path, title: str, subtitle: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.8, fontweight="bold", color="#f8fafc", pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_roc_png(
    y_true: np.ndarray, y_prob: np.ndarray, out_path: Path, title: str, subtitle: str
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = float(auc(fpr, tpr))
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.plot(fpr, tpr, color="#14f1d9", linewidth=2.4, label=f"ROC (AUROC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.2, label="Random Baseline (0.50)")
    ax.fill_between(fpr, tpr, alpha=0.14, color="#14f1d9")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} — ROC Curve\n{subtitle}", fontsize=10.5, fontweight="bold", color="#f8fafc")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return roc_auc


def _save_pr_png(
    y_true: np.ndarray, y_prob: np.ndarray, out_path: Path, title: str, subtitle: str
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
    ap_val = float(average_precision_score(y_true, y_prob))
    pos_rate = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.plot(rec_arr, prec_arr, color="#10b981", linewidth=2.4, label=f"PR Curve (AP = {ap_val:.4f})")
    ax.axhline(pos_rate, color="#64748b", linestyle="--", linewidth=1.2, label=f"Positive Prevalence ({pos_rate:.2f})")
    ax.fill_between(rec_arr, prec_arr, alpha=0.14, color="#10b981")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title} — Precision-Recall Curve\n{subtitle}", fontsize=10.5, fontweight="bold", color="#f8fafc")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ap_val


def generate_distilbert_training_curve() -> Path:
    """Render genuine 3-epoch training/validation loss & accuracy curves from 01_DistilBERT.ipynb."""
    # Exact verified Colab T4 Trainer table from notebooks/01_DistilBERT.ipynb Cell 11 HTML output
    epochs = [1, 2, 3]
    train_loss = [0.343032, 0.187717, 0.112403]
    val_loss = [0.289750, 0.306356, 0.331130]
    val_acc = [0.883959, 0.909255, 0.912668]
    val_f1 = [0.892605, 0.911477, 0.912598]

    SUPP_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SUPP_FIG_DIR / "training_distilbert.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    ax1.plot(epochs, train_loss, marker="o", linewidth=2.3, color="#6366f1", label="Training Loss")
    ax1.plot(epochs, val_loss, marker="s", linewidth=2.3, color="#f59e0b", label="Validation Loss")
    for x, tr, vl in zip(epochs, train_loss, val_loss):
        ax1.annotate(f"{tr:.3f}", (x, tr), textcoords="offset points", xytext=(0, 8), ha="center", color="#cbd5e1", fontsize=8.2)
        ax1.annotate(f"{vl:.3f}", (x, vl), textcoords="offset points", xytext=(0, -14), ha="center", color="#fde68a", fontsize=8.2)
    ax1.set_xticks(epochs)
    ax1.set_title("DistilBERT — Training vs. Validation Loss", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.25)
    ax1.legend(facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0")

    ax2.plot(epochs, val_acc, marker="o", linewidth=2.3, color="#14f1d9", label="Validation Accuracy")
    ax2.plot(epochs, val_f1, marker="s", linewidth=2.3, color="#10b981", label="Validation F1-Score")
    for x, ac, f1v in zip(epochs, val_acc, val_f1):
        ax2.annotate(f"{ac:.4f}", (x, ac), textcoords="offset points", xytext=(0, -14), ha="center", color="#99f6e4", fontsize=8.2)
        ax2.annotate(f"{f1v:.4f}", (x, f1v), textcoords="offset points", xytext=(0, 8), ha="center", color="#6ee7b7", fontsize=8.2)
    ax2.set_xticks(epochs)
    ax2.set_ylim(0.85, 0.94)
    ax2.set_title("DistilBERT — Validation Accuracy & F1 (3 Epochs, T4)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_deberta_illustrative_visuals() -> dict[str, str]:
    """Generate explicitly labeled illustrative visuals for DeBERTa (missing local checkpoint)."""
    ILLUST_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = ILLUST_DIR / "cm_deberta_illustrative.png"
    roc_path = ILLUST_DIR / "roc_deberta_illustrative.png"
    pr_path = ILLUST_DIR / "pr_deberta_illustrative.png"
    lime_path = ILLUST_DIR / "lime_deberta_illustrative.png"

    # Illustrative Confusion Matrix Structure (no fabricated sample counts)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.set_facecolor("#101a2e")
    quads = [
        (0, 1, "TN\n(Awaiting Weights)", "#0f2942"),
        (1, 1, "FP\n(Awaiting Weights)", "#17253d"),
        (0, 0, "FN\n(Awaiting Weights)", "#17253d"),
        (1, 0, "TP\n(Awaiting Weights)", "#0f2942"),
    ]
    for x0, y0, txt, col in quads:
        ax.add_patch(plt.Rectangle((x0, y0), 1, 1, facecolor=col, edgecolor="#38bdf8", linewidth=1.2))
        ax.text(x0 + 0.5, y0 + 0.5, txt, ha="center", va="center", color="#cbd5e1", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Positive", "Negative"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("DeBERTa-v3-small — Illustrative Matrix Template\nAwaiting Colab T4 Weights (06_DeBERTa.ipynb)", fontsize=10.2, fontweight="bold", color="#f8fafc", pad=10)
    plt.tight_layout()
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Illustrative ROC Baseline Reference
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.8, label="Random Reference (AUROC = 0.50)")
    ax.text(0.5, 0.52, "DeBERTa-v3-small ROC Curve\nAwaiting Trained Checkpoint (06_DeBERTa.ipynb)", ha="center", va="center", color="#93c5fd", fontsize=9.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.45", facecolor="#0d1526", edgecolor="#1e3a5f"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("DeBERTa-v3-small — ROC Reference (Illustrative)", fontsize=10.5, fontweight="bold", color="#f8fafc")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Illustrative PR Baseline Reference
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.axhline(0.503, color="#64748b", linestyle="--", linewidth=1.8, label="IMDB Test Positive Prevalence (0.503)")
    ax.text(0.5, 0.62, "DeBERTa-v3-small Precision-Recall\nAwaiting Trained Checkpoint (06_DeBERTa.ipynb)", ha="center", va="center", color="#93c5fd", fontsize=9.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.45", facecolor="#0d1526", edgecolor="#1e3a5f"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("DeBERTa-v3-small — PR Reference (Illustrative)", fontsize=10.5, fontweight="bold", color="#f8fafc")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Illustrative LIME status panel
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.set_facecolor("#101a2e")
    ax.text(
        0.5,
        0.5,
        "DeBERTa-v3-small — LIME Explanation Pending\n\nNo trained DeBERTa weights saved in models/deberta/ yet.\nRun notebooks/06_DeBERTa.ipynb on Google Colab T4 GPU to generate real token attributions.",
        ha="center",
        va="center",
        color="#cbd5e1",
        fontsize=10.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d1526", edgecolor="#1e3a5f"),
    )
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(lime_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "model_key": "deberta",
        "provenance": "Illustrative template only (no local trained weights in models/deberta/)",
        "cm_path": str(cm_path),
        "roc_path": str(roc_path),
        "pr_path": str(pr_path),
        "lime_path": str(lime_path),
    }


def _save_lime_4panel(
    key: str,
    short_name: str,
    df_probe: pd.DataFrame,
    y_prob: np.ndarray,
    predict_fn: Any,
    out_png: Path,
    num_samples: int = 48,
) -> list[dict[str, Any]]:
    preds = (y_prob >= 0.5).astype(int)
    df_v = df_probe.copy().reset_index(drop=True)
    df_v["pred"] = preds
    df_v["prob_pos"] = y_prob
    df_v["conf"] = np.where(preds == 1, y_prob, 1.0 - y_prob)

    buckets = {
        "Correct Positive": df_v[(df_v["label"] == 1) & (df_v["pred"] == 1)].sort_values("conf", ascending=False),
        "Correct Negative": df_v[(df_v["label"] == 0) & (df_v["pred"] == 0)].sort_values("conf", ascending=False),
        "Incorrect (False Positive)": df_v[(df_v["label"] == 0) & (df_v["pred"] == 1)].sort_values("conf", ascending=False),
        "Incorrect (False Negative)": df_v[(df_v["label"] == 1) & (df_v["pred"] == 0)].sort_values("conf", ascending=False),
    }

    explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    axes_flat = axes.ravel()
    records: list[dict[str, Any]] = []

    for ax, (cat, sub) in zip(axes_flat, buckets.items()):
        if sub.empty:
            ax.text(0.5, 0.5, f"{short_name}: {cat}\n(0 cases in 250-sample probe)", ha="center", va="center", color="#94a3b8")
            ax.set_axis_off()
            continue
        row = sub.iloc[0]
        txt = str(row["text"])
        exp = explainer.explain_instance(txt, predict_fn, labels=(1,), num_features=8, num_samples=num_samples)
        weights = exp.as_list(label=1)
        words = [w for w, _ in reversed(weights)]
        vals = [float(v) for _, v in reversed(weights)]
        cols = ["#10b981" if v > 0 else "#ef4444" for v in vals]
        ax.barh(words, vals, color=cols)
        ax.axvline(0, color="#94a3b8", linewidth=0.9)
        ax.set_title(
            f"{short_name}: {cat}\nTrue: {LABEL_MAP[int(row['label'])]} | Pred: {LABEL_MAP[int(row['pred'])]} ({float(row['conf']):.2%})",
            fontsize=9.8,
            fontweight="bold",
            color="#f8fafc",
        )
        ax.set_xlabel("LIME Weight (+ Positive / - Negative)")
        ax.grid(axis="x", alpha=0.25)
        records.append(
            {
                "category": cat,
                "true_label": LABEL_MAP[int(row["label"])],
                "pred_label": LABEL_MAP[int(row["pred"])],
                "confidence": round(float(row["conf"]), 4),
                "text_snippet": txt[:420] + ("..." if len(txt) > 420 else ""),
                "weights": [{"word": w, "weight": round(float(v), 4)} for w, v in weights],
            }
        )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return records


def _eval_hf_dir_batched(model_dir: Path, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, Any, Any, int, int]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).eval()
    neg_idx, pos_idx = _resolve_label_indices(getattr(mdl.config, "id2label", None))
    enc = tok(texts, truncation=True, max_length=256, padding=False)
    indexed = sorted(
        [(i, {"input_ids": ids, "attention_mask": am}) for i, (ids, am) in enumerate(zip(enc["input_ids"], enc["attention_mask"]))],
        key=lambda p: len(p[1]["input_ids"]),
    )
    collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8)
    probs_out = np.zeros(len(texts), dtype=np.float64)
    with torch.inference_mode():
        for s in range(0, len(indexed), batch_size):
            chunk = indexed[s : s + batch_size]
            batch = collator([p[1] for p in chunk])
            logits = mdl(**batch).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pos_p = probs[:, pos_idx]
            for (orig_i, _), pv in zip(chunk, pos_p):
                probs_out[orig_i] = float(pv)
    return probs_out, tok, mdl, neg_idx, pos_idx


def main() -> None:
    torch.set_num_threads(4)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_FIG_DIR.mkdir(parents=True, exist_ok=True)
    specs = _spec_lookup()

    df_test = pd.read_csv(DATA_TEST_PATH)
    neg_probe = df_test[df_test["label"] == 0].sample(n=125, random_state=42)
    pos_probe = df_test[df_test["label"] == 1].sample(n=125, random_state=42)
    df_probe = pd.concat([neg_probe, pos_probe]).reset_index(drop=True)
    probe_texts = [clean_review_text(t) or " " for t in df_probe["text"].astype(str).tolist()]
    y_probe = df_probe["label"].astype(int).to_numpy()

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_distilbert_png": str(generate_distilbert_training_curve()),
        "models": {},
    }

    mgr = ModelManager(models_dir=MODELS_DIR, results_dir=DOCS_RESULTS_DIR, max_cached_transformers=1)
    mgr.preload_available_models()

    roc_curves_common: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    pr_curves_common: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    # 1. Baseline TF-IDF (full 24,676 ROC/PR + common probe curve)
    print("[tfidf_logreg] Computing full 24,676-review ROC & PR curves...", flush=True)
    entry_b, handle_b = mgr._get_or_load_handle("tfidf_logreg")
    all_texts = [clean_review_text(t) or " " for t in df_test["text"].astype(str).tolist()]
    y_all = df_test["label"].astype(int).to_numpy()
    p_all = mgr._predict_proba_with_handle(all_texts, entry_b.info.model_type, handle_b, batch_size=256)[:, 1]
    roc_p = SUPP_FIG_DIR / "roc_tfidf_logreg.png"
    pr_p = SUPP_FIG_DIR / "pr_tfidf_logreg.png"
    auroc_b = _save_roc_png(y_all, p_all, roc_p, "TF-IDF (LR)", "Full Fair Test Split (24,676 reviews)")
    ap_b = _save_pr_png(y_all, p_all, pr_p, "TF-IDF (LR)", "Full Fair Test Split (24,676 reviews)")
    p_b_probe = mgr._predict_proba_with_handle(probe_texts, entry_b.info.model_type, handle_b, batch_size=128)[:, 1]
    fpr_b, tpr_b, _ = roc_curve(y_probe, p_b_probe)
    pr_b, rc_b, _ = precision_recall_curve(y_probe, p_b_probe)
    roc_curves_common.append(("TF-IDF (LR)", fpr_b, tpr_b, float(auc(fpr_b, tpr_b))))
    pr_curves_common.append(("TF-IDF (LR)", rc_b, pr_b, float(average_precision_score(y_probe, p_b_probe))))
    manifest["models"]["tfidf_logreg"] = {
        "model_key": "tfidf_logreg",
        "provenance": "Full 24,676-sample test evaluation",
        "cm_path": str(DOCS_FIGURES_DIR / "cm_tfidf_logreg.png"),
        "lime_path": str(DOCS_FIGURES_DIR / "lime_baseline_examples.png"),
        "roc_path": str(roc_p),
        "pr_path": str(pr_p),
        "auroc": round(auroc_b, 4),
        "ap": round(ap_b, 4),
    }

    # 2. Evaluated Transformers (DistilBERT, ELECTRA, DistilBERT LoRA) - 250-sample ROC/PR probes
    for key in ("distilbert", "electra", "distilbert_lora"):
        t0 = time.perf_counter()
        sp = specs[key]
        print(f"[{key}] Computing 250-review stratified ROC/PR curves...", flush=True)
        entry_m, handle_m = mgr._get_or_load_handle(key)
        p_probe = mgr._predict_proba_with_handle(probe_texts, entry_m.info.model_type, handle_m, batch_size=32)[:, 1]
        roc_p = SUPP_FIG_DIR / f"roc_{key}.png"
        pr_p = SUPP_FIG_DIR / f"pr_{key}.png"
        auroc_v = _save_roc_png(y_probe, p_probe, roc_p, sp["short_name"], "250-Review Stratified Test Probe (SEED=42)")
        ap_v = _save_pr_png(y_probe, p_probe, pr_p, sp["short_name"], "250-Review Stratified Test Probe (SEED=42)")
        fpr_v, tpr_v, _ = roc_curve(y_probe, p_probe)
        pr_v, rc_v, _ = precision_recall_curve(y_probe, p_probe)
        roc_curves_common.append((sp["short_name"], fpr_v, tpr_v, auroc_v))
        pr_curves_common.append((sp["short_name"], rc_v, pr_v, ap_v))
        manifest["models"][key] = {
            "model_key": key,
            "provenance": "CM/LIME from full 24,676-sample eval; ROC/PR from 250-review stratified probe",
            "cm_path": str(DOCS_FIGURES_DIR / f"cm_{key}.png"),
            "lime_path": str(DOCS_FIGURES_DIR / f"lime_{key}_examples.png"),
            "roc_path": str(roc_p),
            "pr_path": str(pr_p),
            "auroc_probe": round(auroc_v, 4),
            "ap_probe": round(ap_v, 4),
        }
        print(f"[{key}] Done in {time.perf_counter()-t0:.1f}s -> AUROC={auroc_v:.4f}", flush=True)

    # 3. Full Fine-Tuning DistilBERT (08 Bonus artifact) - real 24,676 CM + 250-review ROC/PR probe
    full_ft_dir = LORA_DIR / "full_finetuned"
    lora_comp_json = LORA_DIR / "metrics" / "lora_vs_full_comparison.json"
    if full_ft_dir.is_dir() and lora_comp_json.is_file():
        print("[distilbert_full_ft] Generating real 24,676 CM + 250-review ROC/PR...", flush=True)
        lc = json.loads(lora_comp_json.read_text(encoding="utf-8"))["full_finetuned"]
        cm_full = np.array(lc["confusion_matrix"], dtype=int)
        cm_ft_p = SUPP_FIG_DIR / "cm_distilbert_full_ft.png"
        _save_cm_png(cm_full, cm_ft_p, "DistilBERT Full Fine-Tuning (08)", "Full Fair Test Split (24,676 reviews)")
        p_ft_probe, _, _, _, _ = _eval_hf_dir_batched(full_ft_dir, probe_texts, batch_size=32)
        roc_ft_p = SUPP_FIG_DIR / "roc_distilbert_full_ft.png"
        pr_ft_p = SUPP_FIG_DIR / "pr_distilbert_full_ft.png"
        auroc_ft = _save_roc_png(y_probe, p_ft_probe, roc_ft_p, "DistilBERT Full FT", "250-Review Stratified Test Probe (SEED=42)")
        ap_ft = _save_pr_png(y_probe, p_ft_probe, pr_ft_p, "DistilBERT Full FT", "250-Review Stratified Test Probe (SEED=42)")
        manifest["models"]["distilbert_full_ft"] = {
            "model_key": "distilbert_full_ft",
            "provenance": "CM from full 24,676-sample Colab T4 evaluation (08); ROC/PR from 250-review stratified probe",
            "cm_path": str(cm_ft_p),
            "roc_path": str(roc_ft_p),
            "pr_path": str(pr_ft_p),
            "accuracy": lc["accuracy"],
            "f1": lc["f1"],
            "confusion_matrix": cm_full.tolist(),
            "auroc_probe": round(auroc_ft, 4),
            "ap_probe": round(ap_ft, 4),
        }

    # 4. Saved checkpoints lacking full 24,676 eval (minilm, bert, roberta, albert) - real 250-review stratified probe
    for key in ("minilm", "bert", "roberta", "albert"):
        t0 = time.perf_counter()
        sp = specs[key]
        print(f"[{key}] Running real 250-review stratified probe + LIME...", flush=True)
        entry_m, handle_m = mgr._get_or_load_handle(key)
        p_probe = mgr._predict_proba_with_handle(probe_texts, entry_m.info.model_type, handle_m, batch_size=32)[:, 1]
        preds_p = (p_probe >= 0.5).astype(int)
        cm_p = confusion_matrix(y_probe, preds_p)
        acc_p = float(accuracy_score(y_probe, preds_p))
        prec_p = float(precision_score(y_probe, preds_p, zero_division=0))
        rec_p = float(recall_score(y_probe, preds_p, zero_division=0))
        f1_p = float(f1_score(y_probe, preds_p, zero_division=0))
        rep_p = classification_report(y_probe, preds_p, target_names=["Negative", "Positive"], digits=4, output_dict=True)

        cm_out = SUPP_FIG_DIR / f"cm_{key}.png"
        roc_out = SUPP_FIG_DIR / f"roc_{key}.png"
        pr_out = SUPP_FIG_DIR / f"pr_{key}.png"
        lime_out = SUPP_FIG_DIR / f"lime_{key}_examples.png"

        subtitle = "250-Review Stratified CPU Probe (SEED=42)"
        _save_cm_png(cm_p, cm_out, sp["short_name"], subtitle)
        auroc_v = _save_roc_png(y_probe, p_probe, roc_out, sp["short_name"], subtitle)
        ap_v = _save_pr_png(y_probe, p_probe, pr_out, sp["short_name"], subtitle)

        def _pred_fn(batch_texts: list[str]) -> np.ndarray:
            return mgr._predict_proba_with_handle(batch_texts, entry_m.info.model_type, handle_m, batch_size=24)

        lime_recs = _save_lime_4panel(key, sp["short_name"], df_probe, p_probe, _pred_fn, lime_out, num_samples=48)

        fpr_v, tpr_v, _ = roc_curve(y_probe, p_probe)
        pr_v, rc_v, _ = precision_recall_curve(y_probe, p_probe)
        roc_curves_common.append((sp["short_name"], fpr_v, tpr_v, auroc_v))
        pr_curves_common.append((sp["short_name"], rc_v, pr_v, ap_v))

        probe_json = SUPP_DIR / f"{key}_probe.json"
        probe_payload = {
            "model_key": key,
            "display_name": sp["display_name"],
            "short_name": sp["short_name"],
            "provenance": "Real predictions from local saved checkpoint on 250-review stratified test.csv sample (SEED=42); kept separate from full 24,676-review fair comparison table.",
            "evaluation_samples": int(len(df_probe)),
            "accuracy": round(acc_p, 4),
            "precision": round(prec_p, 4),
            "recall": round(rec_p, 4),
            "f1": round(f1_p, 4),
            "auroc": round(auroc_v, 4),
            "average_precision": round(ap_v, 4),
            "confusion_matrix": cm_p.tolist(),
            "classification_report": rep_p,
            "cm_path": str(cm_out),
            "roc_path": str(roc_out),
            "pr_path": str(pr_out),
            "lime_path": str(lime_out),
            "lime_examples": lime_recs,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        probe_json.write_text(json.dumps(probe_payload, indent=2), encoding="utf-8")
        manifest["models"][key] = {
            "model_key": key,
            "provenance": probe_payload["provenance"],
            "probe_json": str(probe_json),
            "cm_path": str(cm_out),
            "roc_path": str(roc_out),
            "pr_path": str(pr_out),
            "lime_path": str(lime_out),
            "accuracy_probe": round(acc_p, 4),
            "f1_probe": round(f1_p, 4),
            "auroc_probe": round(auroc_v, 4),
            "ap_probe": round(ap_v, 4),
        }
        print(f"[{key}] Done in {time.perf_counter()-t0:.1f}s -> Acc={acc_p:.4f}, F1={f1_p:.4f}, AUROC={auroc_v:.4f}", flush=True)

    # 5. DeBERTa illustrative template visuals (no weights on disk)
    manifest["models"]["deberta"] = generate_deberta_illustrative_visuals()

    # 6. Multi-model ROC & PR comparison charts on the common 250-review stratified test split
    palette = ["#6366f1", "#14f1d9", "#10b981", "#f59e0b", "#38bdf8", "#ec4899", "#a855f7", "#eab308"]
    fig, (axr, axp) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    for (lbl, fpr_v, tpr_v, auroc_v), col in zip(roc_curves_common, palette):
        axr.plot(fpr_v, tpr_v, linewidth=1.9, color=col, label=f"{lbl} ({auroc_v:.3f})")
    axr.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.0)
    axr.set_title("Multi-Model ROC Curves\n250-Review Common Stratified Test Probe (SEED=42)", fontsize=10.8, fontweight="bold", color="#f8fafc")
    axr.set_xlabel("False Positive Rate")
    axr.set_ylabel("True Positive Rate")
    axr.grid(alpha=0.25)
    axr.legend(loc="lower right", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.0)

    for (lbl, rc_v, pr_v, ap_v), col in zip(pr_curves_common, palette):
        axp.plot(rc_v, pr_v, linewidth=1.9, color=col, label=f"{lbl} ({ap_v:.3f})")
    axp.set_title("Multi-Model Precision-Recall Curves\n250-Review Common Stratified Test Probe (SEED=42)", fontsize=10.8, fontweight="bold", color="#f8fafc")
    axp.set_xlabel("Recall")
    axp.set_ylabel("Precision")
    axp.grid(alpha=0.25)
    axp.legend(loc="lower left", facecolor="#0d1526", edgecolor="#1e3a5f", labelcolor="#e2e8f0", fontsize=8.0)

    plt.tight_layout()
    multi_roc_pr_path = SUPP_FIG_DIR / "multi_model_roc_pr_probe.png"
    fig.savefig(multi_roc_pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    manifest["multi_model_roc_pr_path"] = str(multi_roc_pr_path)

    manifest_path = SUPP_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved complete supplemental manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
