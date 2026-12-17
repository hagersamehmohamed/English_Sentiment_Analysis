"""Gradio Blocks GUI connected to the FastAPI Sentiment Analysis backend.

Preserves the dark cinematic dashboard design from
``notebooks/00_Data_Preprocessing_Baseline.ipynb`` while delegating all model
discovery and sentiment inference to the FastAPI backend via ``SentimentAPIClient``.
"""

from __future__ import annotations

import argparse
import html as html_lib
import inspect
import json
from pathlib import Path
import threading
import time
from typing import Any, Optional

from api.schemas import clean_review_text
from gui import PROJECT_ROOT, sanitize_windows_sslkeylogfile

sanitize_windows_sslkeylogfile()

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from gui.api_client import SentimentAPIClient, get_api_base_url  # noqa: E402
from scripts.evaluate_comparison import (  # noqa: E402
    build_comparison_dataframe,
    build_metric_chart,
    generate_comparison_artifacts,
    load_verified_results,
)

DATA_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"
MODELS_DIR = PROJECT_ROOT / "models"

COMPARISON_TABLE_HEADERS: list[str] = [
    "Model",
    "Model Type",
    "Training Status",
    "Evaluation Status",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "Training Time (seconds)",
    "Inference Time (ms/sample)",
    "Inference Speed (samples/second)",
    "Model Size (MB)",
    "Total Parameters",
    "Train Dataset Size",
    "Validation Dataset Size",
    "Test Dataset Size",
    "Evaluation Date",
]

CLS_REPORT_HEADERS: list[str] = ["Class", "Precision", "Recall", "F1-Score", "Support"]

MODEL_ORDER: list[tuple[str, str, str]] = [
    ("tfidf_logreg", "TF-IDF + Logistic Regression (Baseline)", "TF-IDF (LR)"),
    ("distilbert", "DistilBERT (distilbert-base-uncased)", "DistilBERT"),
    ("bert", "BERT-base (bert-base-uncased)", "BERT-base"),
    ("roberta", "RoBERTa-base (roberta-base)", "RoBERTa"),
    ("albert", "ALBERT-base-v2 (albert-base-v2)", "ALBERT"),
    ("electra", "ELECTRA-small (google/electra-small-discriminator)", "ELECTRA"),
    ("deberta", "DeBERTa-v3-small (microsoft/deberta-v3-small)", "DeBERTa-v3"),
    ("minilm", "MiniLM-L12 (microsoft/MiniLM-L12-H384-uncased)", "MiniLM"),
    ("distilbert_lora", "DistilBERT LoRA (PEFT Adapter)", "DistilBERT LoRA"),
]
FIGURES_DIR = DOCS_DIR / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LORA_COMP_DIR = ARTIFACTS_DIR / "lora_comparison"
SUPP_EVAL_DIR = ARTIFACTS_DIR / "supplemental_eval"
ILLUST_VIS_DIR = ARTIFACTS_DIR / "illustrative_visuals"


def load_supplemental_manifest() -> dict[str, Any]:
    """Load generated supplemental ROC/PR/probe/illustrative manifest if present."""
    mp = SUPP_EVAL_DIR / "manifest.json"
    if not mp.is_file():
        return {}
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_probe_result(model_key: Optional[str]) -> Optional[dict[str, Any]]:
    """Load real 250-review CPU probe metrics/CM/LIME for checkpoints lacking full 24,676 eval."""
    if not model_key:
        return None
    if model_key == "distilbert_full_ft":
        mp = LORA_COMP_DIR / "metrics" / "lora_vs_full_comparison.json"
        if mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding="utf-8")).get("full_finetuned")
                if isinstance(data, dict) and data.get("confusion_matrix"):
                    cm = data["confusion_matrix"]
                    return {
                        "model_key": "distilbert_full_ft",
                        "display_name": "DistilBERT Full Fine-Tuning (08 Bonus)",
                        "short_name": "DistilBERT Full FT",
                        "accuracy": data.get("accuracy"),
                        "precision": data.get("precision"),
                        "recall": data.get("recall"),
                        "f1": data.get("f1"),
                        "confusion_matrix": cm,
                        "evaluation_samples": int(sum(sum(r) for r in cm)),
                        "provenance": "Full fair test split (24,676 reviews — 08_LoRA_vs_Full_Fine_Tuning.ipynb)",
                        "is_full": True,
                    }
            except Exception:
                return None
    pp = SUPP_EVAL_DIR / f"{model_key}_probe.json"
    if not pp.is_file():
        return None
    try:
        data = json.loads(pp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def get_eval_figure_paths(model_key: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Return Confusion Matrix and LIME PNG paths (docs/figures -> supplemental probe -> illustrative)."""
    if not model_key:
        return None, None
    cm_path = FIGURES_DIR / f"cm_{model_key}.png"
    lime_name = "lime_baseline_examples.png" if model_key == "tfidf_logreg" else f"lime_{model_key}_examples.png"
    lime_path = FIGURES_DIR / lime_name
    cm_out = str(cm_path) if cm_path.is_file() else None
    lime_out = str(lime_path) if lime_path.is_file() else None

    supp = load_supplemental_manifest().get("models", {}).get(model_key, {})
    if not cm_out and supp.get("cm_path") and Path(supp["cm_path"]).is_file():
        cm_out = str(supp["cm_path"])
    if not lime_out and supp.get("lime_path") and Path(supp["lime_path"]).is_file():
        lime_out = str(supp["lime_path"])
    return cm_out, lime_out


def get_eval_curve_paths(model_key: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str], str]:
    """Return (roc_png, pr_png, training_png, provenance_note) for model_key."""
    if not model_key:
        return None, None, None, ""
    manifest = load_supplemental_manifest()
    entry = manifest.get("models", {}).get(model_key, {})
    roc_p = str(entry["roc_path"]) if entry.get("roc_path") and Path(entry["roc_path"]).is_file() else None
    pr_p = str(entry["pr_path"]) if entry.get("pr_path") and Path(entry["pr_path"]).is_file() else None
    train_p = None
    if model_key in ("distilbert", "distilbert_full_ft"):
        tp = manifest.get("training_distilbert_png")
        if tp and Path(tp).is_file():
            train_p = str(tp)
    return roc_p, pr_p, train_p, str(entry.get("provenance") or "")


def get_homepage_visual_gallery_entries() -> list[dict[str, Any]]:
    """Return verified Confusion Matrix, LIME, and checkpoint status entries for all 9 models."""
    res = load_all_results()
    comp_df = build_comparison_dataframe(results_dir=RESULTS_DIR, models_dir=MODELS_DIR)
    row_by_key = {row["Model Key"]: row for _, row in comp_df.iterrows()}
    supp_models = load_supplemental_manifest().get("models", {})
    entries: list[dict[str, Any]] = []
    for key, display_name, short_name in MODEL_ORDER:
        cm_path, lime_path = get_eval_figure_paths(key)
        roc_path, pr_path, train_curve_path, supp_prov = get_eval_curve_paths(key)
        supp_m = supp_models.get(key, {})
        row = row_by_key.get(key)
        status_str = str(row["Evaluation Status"]) if row is not None else "Pending Eval"
        train_status = str(row["Training Status"]) if row is not None else "Pending"
        size_mb = row["Model Size (MB)"] if row is not None and pd.notna(row["Model Size (MB)"]) else None
        params_val = row["Total Parameters"] if row is not None and pd.notna(row["Total Parameters"]) else None
        if key in res:
            r = res[key]
            tm = r.get("test_metrics") or r
            cm = r.get("confusion_matrix")
            tn, fp, fn, tp = (int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])) if cm else (0, 0, 0, 0)
            auroc_val = supp_m.get("auroc") if supp_m.get("auroc") is not None else supp_m.get("auroc_probe")
            entries.append(
                {
                    "key": key,
                    "display_name": display_name,
                    "short_name": short_name,
                    "evaluated": True,
                    "status": status_str,
                    "training_status": train_status,
                    "cm_path": cm_path,
                    "lime_path": lime_path,
                    "roc_path": roc_path,
                    "pr_path": pr_path,
                    "training_curve_path": train_curve_path,
                    "auroc": float(auroc_val) if auroc_val is not None else None,
                    "accuracy": float(tm["accuracy"]) if tm.get("accuracy") is not None else None,
                    "f1": float(tm["f1"]) if tm.get("f1") is not None else None,
                    "tp": tp,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "size_mb": float(size_mb) if size_mb is not None else None,
                    "total_params": int(params_val) if params_val is not None else None,
                }
            )
        else:
            probe = load_probe_result(key)
            is_illus = "Illustrative" in supp_prov or (key == "deberta" and probe is None)
            entries.append(
                {
                    "key": key,
                    "display_name": display_name,
                    "short_name": short_name,
                    "evaluated": False,
                    "is_probe": bool(probe),
                    "is_illustrative": is_illus,
                    "status": status_str,
                    "training_status": train_status,
                    "cm_path": cm_path,
                    "lime_path": lime_path,
                    "roc_path": roc_path,
                    "pr_path": pr_path,
                    "provenance": supp_prov,
                    "accuracy": probe.get("accuracy") if probe else None,
                    "f1": probe.get("f1") if probe else None,
                    "auroc": probe.get("auroc") if probe else None,
                    "tp": int(probe["confusion_matrix"][1][1]) if probe and probe.get("confusion_matrix") else None,
                    "tn": int(probe["confusion_matrix"][0][0]) if probe and probe.get("confusion_matrix") else None,
                    "fp": int(probe["confusion_matrix"][0][1]) if probe and probe.get("confusion_matrix") else None,
                    "fn": int(probe["confusion_matrix"][1][0]) if probe and probe.get("confusion_matrix") else None,
                    "size_mb": float(size_mb) if size_mb is not None else None,
                    "total_params": int(params_val) if params_val is not None else None,
                }
            )
    return entries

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

CUSTOM_CSS = """
:root, .gradio-container, .gradio-container.dark {
    --body-background-fill: #04070d !important;
    --background-fill-primary: #0b1221 !important;
    --background-fill-secondary: #0f172a !important;
    --block-background-fill: #0d1526 !important;
    --block-border-color: #1e3a5f !important;
    --block-label-background-fill: #0f243e !important;
    --block-label-border-color: #1e3a5f !important;
    --block-label-text-color: #93c5fd !important;
    --block-title-text-color: #f8fafc !important;
    --body-text-color: #e2e8f0 !important;
    --body-text-color-subdued: #94a3b8 !important;
    --border-color-primary: #1e3a5f !important;
    --input-background-fill: #0a1120 !important;
    --input-border-color: #1e3a5f !important;
    --button-secondary-background-fill: #0f243e !important;
    --button-secondary-background-fill-hover: #173558 !important;
    --button-secondary-border-color: #2563eb55 !important;
    --button-secondary-text-color: #e2e8f0 !important;
    --checkbox-background-color: #0a1120 !important;
    --checkbox-border-color: #1e3a5f !important;
    --table-even-background-fill: #0b1221 !important;
    --table-odd-background-fill: #101a2e !important;
    --table-border-color: #1e3a5f !important;
}
.gradio-container {
    background: radial-gradient(circle at top right, #0f2942 0%, #060b14 55%, #04070d 100%) !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container .prose li,
.gradio-container .prose strong,
.gradio-container label,
.gradio-container span,
.gradio-container strong {
    color: #e2e8f0 !important;
}
.gradio-container .prose code {
    background: #0f243e !important;
    color: #14f1d9 !important;
    padding: 2px 6px !important;
    border-radius: 5px !important;
}
.gradio-container input:not([type="radio"]):not([type="checkbox"]),
.gradio-container textarea,
.gradio-container select {
    background: #0a1120 !important;
    color: #f8fafc !important;
    border-color: #1e3a5f !important;
}
.gradio-container .wrap,
.gradio-container .secondary-wrap {
    background: #0a1120 !important;
    color: #f8fafc !important;
    border-color: #1e3a5f !important;
}
.gradio-container table,
.gradio-container th,
.gradio-container td {
    background-color: #0b1221 !important;
    color: #e2e8f0 !important;
    border-color: #1e3a5f !important;
}
.gradio-container th {
    background-color: #0f243e !important;
    color: #14f1d9 !important;
    font-weight: 700 !important;
}
.gradio-container .plot-container,
.gradio-container .matplotlib {
    background: transparent !important;
    border-color: #1e3a5f !important;
}
.dark-card {
    background: rgba(13, 21, 38, 0.96) !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 14px !important;
    padding: 14px !important;
    color: #e2e8f0 !important;
}
.analyze-btn {
    background: linear-gradient(90deg, #10b981, #14f1d9) !important;
    color: #04131c !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 10px !important;
}
.analyze-btn span {
    color: #04131c !important;
}
.nav-radio label {
    background: #0d1526 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 10px !important;
    color: #cbd5e1 !important;
    margin-bottom: 6px !important;
}
.nav-radio label.selected {
    background: #0f2942 !important;
    border-color: #10b981 !important;
    color: #f8fafc !important;
}
.nav-radio input[type="radio"] {
    appearance: none !important;
    -webkit-appearance: none !important;
    width: 16px !important;
    height: 16px !important;
    min-width: 16px !important;
    border-radius: 50% !important;
    background: #0a1120 !important;
    background-image: none !important;
    border: 2px solid #475569 !important;
    position: relative !important;
    flex-shrink: 0 !important;
}
.nav-radio input[type="radio"]:checked,
.nav-radio input[type="radio"]:checked:hover,
.nav-radio input[type="radio"]:checked:focus {
    background: #10b981 !important;
    background-color: #10b981 !important;
    background-image: none !important;
    border-color: #10b981 !important;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28) !important;
}
.nav-radio input[type="radio"]:checked::after {
    content: "" !important;
    width: 6px !important;
    height: 6px !important;
    background-color: #ecfdf5 !important;
    border-radius: 50% !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
}
.full-figure-img {
    background: #0b1221 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 10px !important;
}
.full-figure-img img {
    width: 100% !important;
    height: auto !important;
    max-height: none !important;
    object-fit: contain !important;
}
.full-figure-img .image-container,
.full-figure-img .image-frame {
    background: #0b1221 !important;
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
}
"""


def load_all_results() -> dict[str, dict[str, Any]]:
    """Load saved evaluation JSON files from ``docs/results/*.json``."""
    return load_verified_results(RESULTS_DIR)


def get_comparison_table_rows() -> list[list[Any]]:
    """Return 17-column comparison rows formatted cleanly without raw 'N/A' strings."""
    df = build_comparison_dataframe(results_dir=RESULTS_DIR, models_dir=MODELS_DIR)
    rows: list[list[Any]] = []
    for _, row in df.iterrows():
        status_hint = str(row.get("Status") or "")
        missing_lbl = "Awaiting Weights" if "Colab" in status_hint else "Pending Eval"
        formatted: list[Any] = []
        for col in COMPARISON_TABLE_HEADERS:
            val = row.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "N/A":
                if col == "Training Time (seconds)" and "Evaluated" in status_hint:
                    formatted.append("Not Recorded")
                else:
                    formatted.append(missing_lbl)
            elif col in {"Total Parameters", "Train Dataset Size", "Validation Dataset Size", "Test Dataset Size"}:
                formatted.append(f"{int(val):,}")
            elif col == "Inference Speed (samples/second)":
                formatted.append(f"{float(val):,.1f}")
            else:
                formatted.append(val)
        rows.append(formatted)
    return rows


def build_classification_report_rows(model_key: Optional[str]) -> list[list[Any]]:
    """Return classification report table rows agreeing with the model's confusion matrix."""
    res = load_all_results()
    r = res.get(model_key or "")
    if r is None:
        r = load_probe_result(model_key)
    if not r:
        return []
    rep = r.get("classification_report")
    if isinstance(rep, dict):
        rows: list[list[Any]] = []
        for cls_key, label in [
            ("Negative", "Negative (0)"),
            ("Positive", "Positive (1)"),
            ("macro avg", "Macro Avg"),
            ("weighted avg", "Weighted Avg"),
        ]:
            if cls_key in rep and isinstance(rep[cls_key], dict):
                entry = rep[cls_key]
                rows.append(
                    [
                        label,
                        round(float(entry["precision"]), 4),
                        round(float(entry["recall"]), 4),
                        round(float(entry["f1-score"]), 4),
                        int(entry["support"]),
                    ]
                )
        if rows:
            return rows

    cm = r.get("confusion_matrix")
    if not cm or len(cm) != 2:
        return []
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    neg_sup, pos_sup = tn + fp, fn + tp
    tot = neg_sup + pos_sup
    p_neg = tn / max(tn + fn, 1)
    r_neg = tn / max(neg_sup, 1)
    f1_neg = (2 * p_neg * r_neg / (p_neg + r_neg)) if (p_neg + r_neg) > 0 else 0.0
    p_pos = tp / max(tp + fp, 1)
    r_pos = tp / max(pos_sup, 1)
    f1_pos = (2 * p_pos * r_pos / (p_pos + r_pos)) if (p_pos + r_pos) > 0 else 0.0
    return [
        ["Negative (0)", round(p_neg, 4), round(r_neg, 4), round(f1_neg, 4), neg_sup],
        ["Positive (1)", round(p_pos, 4), round(r_pos, 4), round(f1_pos, 4), pos_sup],
        ["Macro Avg", round((p_neg + p_pos) / 2, 4), round((r_neg + r_pos) / 2, 4), round((f1_neg + f1_pos) / 2, 4), tot],
        [
            "Weighted Avg",
            round((p_neg * neg_sup + p_pos * pos_sup) / max(tot, 1), 4),
            round((r_neg * neg_sup + r_pos * pos_sup) / max(tot, 1), 4),
            round((f1_neg * neg_sup + f1_pos * pos_sup) / max(tot, 1), 4),
            tot,
        ],
    ]


def build_dashboard_status_html(
    client: SentimentAPIClient,
    meta_by_key: dict[str, dict[str, Any]],
    api_error: Optional[str] = None,
    n_clean_reviews: int = 0,
) -> str:
    """Build live Dashboard Status HTML from API health, checkpoints, and results sync."""
    health_res = client.check_health() if not api_error else None
    backend_ok = bool(health_res and health_res.ok and health_res.data)
    health_data = health_res.data if backend_ok and health_res.data else {}
    api_status = str(health_data.get("status", "unreachable")) if backend_ok else "offline"
    device_str = str(health_data.get("device", "unknown")) if backend_ok else "Offline"
    avail_list = list(health_data.get("available_models", []))
    if not avail_list and meta_by_key:
        avail_list = [k for k, m in meta_by_key.items() if m.get("available", True)]

    df = build_comparison_dataframe(results_dir=RESULTS_DIR, models_dir=MODELS_DIR)
    total_models = len(df)
    full_eval_rows = df[df["Evaluation Status"] == "Fully Trained & Evaluated"]
    trained_count = sum(
        1
        for _, row in df.iterrows()
        if str(row["Training Status"]).startswith(("Completed", "Pre-Benchmark"))
    )
    eval_dates = [
        str(d) for d in df["Evaluation Date"].tolist()
        if isinstance(d, str) and d.strip() not in ("", "N/A", "Pending Eval", "Pending")
    ]
    last_eval = max(eval_dates) if eval_dates else "None yet"

    csv_path = DOCS_DIR / "model_comparison.csv"
    synced = False
    if csv_path.is_file():
        try:
            disk_df = pd.read_csv(csv_path)
            synced = list(disk_df.columns) == list(df.columns) and len(disk_df) == len(df)
        except Exception:
            synced = False

    conn_color = "#10b981" if backend_ok else "#ef4444"
    conn_label = "Connected" if backend_ok else "Disconnected"
    sync_color = "#10b981" if synced else "#94a3b8"
    sync_label = "Synced" if synced else "Needs Refresh"
    avail_txt = ", ".join(avail_list) if avail_list else "None"

    return f"""
    <div style="background:#0d1526;border:1px solid #1e3a5f;border-radius:12px;padding:12px;font-size:11.8px;color:#e2e8f0;line-height:1.6;">
      <div style="color:#14f1d9;font-weight:700;margin-bottom:6px;font-size:13px;">Dashboard Status</div>
      <div style="color:#e2e8f0;">Backend: <strong style="color:{conn_color};">{conn_label}</strong> <span style="color:#cbd5e1;">({html_lib.escape(api_status)}, {html_lib.escape(device_str)})</span></div>
      <div style="color:#e2e8f0;">Clean Reviews: <strong style="color:#f8fafc;">{n_clean_reviews:,}</strong></div>
      <div style="color:#e2e8f0;">Models Ready: <strong style="color:#f8fafc;">{len(avail_list)}/{total_models}</strong> <span style="color:#94a3b8;">({html_lib.escape(avail_txt)})</span></div>
      <div style="color:#e2e8f0;">Saved Checkpoints: <strong style="color:#f8fafc;">{trained_count}/{total_models}</strong></div>
      <div style="color:#e2e8f0;">Fully Trained &amp; Evaluated: <strong style="color:#10b981;">{len(full_eval_rows)}/{total_models}</strong></div>
      <div style="color:#e2e8f0;">Last Evaluation: <span style="color:#cbd5e1;">{html_lib.escape(last_eval)}</span></div>
      <div style="color:#e2e8f0;">Results Sync: <strong style="color:{sync_color};">{sync_label}</strong></div>
    </div>
    """


def _resolve_status_label(model_meta: dict[str, Any]) -> str:
    explicit = str(model_meta.get("status_label") or "").strip()
    if explicit == "Fully Trained & Evaluated":
        return "Fully Trained & Evaluated"
    if model_meta.get("evaluated") and not model_meta.get("experimental"):
        return "Fully Trained & Evaluated"
    if model_meta.get("status") == "missing_checkpoint" or model_meta.get("available") is False:
        return "Awaiting Colab Weights"
    return "Ready for Inference"


def _status_badge_html(status_label: str, tooltip: str = "") -> str:
    style_map = {
        "Fully Trained & Evaluated": ("rgba(16,185,129,0.16)", "#10b981", "#6ee7b7"),
        "Ready for Inference": ("rgba(56,189,248,0.12)", "#38bdf8", "#bae6fd"),
        "Awaiting Colab Weights": ("rgba(148,163,184,0.10)", "#475569", "#94a3b8"),
        "Real-Time Live": ("rgba(20,241,217,0.14)", "#14f1d9", "#99f6e4"),
    }
    bg, border, fg = style_map.get(status_label, ("rgba(148,163,184,0.14)", "#64748b", "#cbd5e1"))
    safe_lbl = html_lib.escape(status_label)
    title_attr = f" title='{html_lib.escape(tooltip)}'" if tooltip else ""
    return (
        f"<span{title_attr} style='display:inline-block;background:{bg};border:1px solid {border};"
        f"color:{fg};border-radius:999px;padding:2px 9px;font-size:11px;font-weight:700;"
        f"letter-spacing:0.02em;vertical-align:middle;'>{safe_lbl}</span>"
    )


def _format_model_choice_label(model_meta: dict[str, Any]) -> str:
    return str(model_meta.get("display_name") or model_meta.get("key") or "Unknown Model")


def fetch_model_catalog(
    client: SentimentAPIClient,
    include_unavailable: bool = False,
) -> tuple[list[tuple[str, str]], Optional[str], dict[str, dict[str, Any]], Optional[str]]:
    """Fetch models from ``GET /models`` (with optional catalog fallback for unavailable models)."""
    res = client.fetch_models(include_unavailable=include_unavailable)
    if not res.ok and include_unavailable:
        res = client.fetch_models(include_unavailable=False)
    if not res.ok or not res.data:
        return [], None, {}, res.error or "Failed to retrieve models from API."

    models_list = res.data.get("models", [])
    choices: list[tuple[str, str]] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    for item in models_list:
        key = str(item.get("key", "")).strip()
        if not key:
            continue
        if key == "tfidf_logreg" and item.get("available") is False:
            continue
        meta_by_key[key] = item
        choices.append((_format_model_choice_label(item), key))

    default_key = res.data.get("default_model")
    if default_key not in meta_by_key:
        default_key = next(
            (k for _, k in choices if meta_by_key[k].get("available", True)),
            choices[0][1] if choices else None,
        )
    return choices, default_key, meta_by_key, None


def format_model_notice_html(
    model_key: Optional[str],
    meta_by_key: dict[str, dict[str, Any]],
    api_error: Optional[str] = None,
    api_url: str = "",
) -> str:
    """Format a compact status bar for the selected model; show errors only when genuinely unusable."""
    if api_error:
        safe_err = html_lib.escape(api_error)
        return (
            "<div style='background:rgba(127,29,29,0.28);border:1px solid #ef4444;"
            "border-radius:8px;padding:8px 10px;font-size:12px;color:#fecaca;margin-top:6px;'>"
            f"<strong>Backend Offline:</strong> {safe_err}"
            "</div>"
        )
    if not model_key or model_key not in meta_by_key:
        return (
            "<div style='font-size:12px;color:#94a3b8;margin-top:6px;padding:4px 2px;'>"
            "Select a model from the dropdown."
            "</div>"
        )

    info = meta_by_key[model_key]
    status_label = _resolve_status_label(info)
    tooltip = str(info.get("note") or info.get("evaluation_scope") or "")
    badge = _status_badge_html(status_label, tooltip=tooltip) if status_label == "Fully Trained & Evaluated" else ""
    short_scope = {
        "Fully Trained & Evaluated": "Completed training & 24,676-review test evaluation.",
        "Ready for Inference": "Model weights loaded and ready for prediction.",
        "Awaiting Colab Weights": "Weights awaiting Colab GPU notebook execution.",
    }.get(status_label, tooltip)

    return (
        "<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;"
        "font-size:12px;color:#94a3b8;margin-top:4px;padding:2px 2px;'>"
        f"{badge}<span>{html_lib.escape(short_scope)}</span>"
        "</div>"
    )


def format_error_card_html(message: str) -> str:
    """Format a safe dark error card when API or validation fails."""
    safe_msg = html_lib.escape(message)
    return (
        "<div style='background:#0d1526;border:1px solid #ef4444;border-radius:14px;padding:16px;'>"
        "<div style='font-size:15px;font-weight:700;color:#fca5a5;margin-bottom:8px;'>"
        "&#9888; Prediction Error"
        "</div>"
        "<div style='background:rgba(127,29,29,0.35);border:1px solid #ef4444;border-radius:10px;"
        f"padding:12px;font-size:13px;color:#fecaca;'>{safe_msg}</div>"
        "</div>"
    )


def format_prediction_card_html(pred: dict[str, Any], live_mode: bool = False) -> str:
    """Format prediction card matching the dark cinematic design."""
    sentiment = str(pred.get("sentiment", "Unknown"))
    confidence = float(pred.get("confidence", 0.0))
    model_name = html_lib.escape(str(pred.get("model_name") or pred.get("model") or "Unknown"))
    model_key = html_lib.escape(str(pred.get("model") or ""))
    inference_ms = float(pred.get("inference_ms", 0.0))
    probs = pred.get("probabilities") or {}
    prob_neg = float(probs.get("Negative", 0.0))
    prob_pos = float(probs.get("Positive", 0.0))
    status_label = str(pred.get("status_label") or "")
    badge_parts: list[str] = []
    if live_mode:
        badge_parts.append(_status_badge_html("Real-Time Live", tooltip="Updated live while typing via FastAPI."))
    if status_label == "Fully Trained & Evaluated":
        badge_parts.append(_status_badge_html("Fully Trained & Evaluated", tooltip="Completed full test evaluation."))
    badge = " ".join(badge_parts)

    is_pos = sentiment == "Positive"
    accent = "#10b981" if is_pos else "#ef4444"
    bg_grad = (
        "linear-gradient(135deg, rgba(16,185,129,0.22), rgba(6,78,59,0.42))"
        if is_pos
        else "linear-gradient(135deg, rgba(239,68,68,0.22), rgba(127,29,29,0.42))"
    )
    icon = "&#128522;" if is_pos else "&#128542;"
    pct = f"{confidence * 100:.0f}%"

    return f"""
    <div style="background:#0d1526;border:1px solid #1e3a5f;border-radius:14px;padding:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap;">
        <span style="font-size:15px;font-weight:700;color:#e2e8f0;">&#128202; Prediction Result</span>
        {badge}
      </div>
      <div style="background:{bg_grad};border:1px solid {accent};border-radius:12px;padding:16px;display:flex;justify-content:space-between;align-items:center;">
        <div style="text-align:center;flex:1;border-right:1px solid rgba(255,255,255,0.12);padding-right:12px;">
          <div style="font-size:34px;line-height:1.1;">{icon}</div>
          <div style="font-size:26px;font-weight:800;color:{accent};margin-top:4px;">{html_lib.escape(sentiment)}</div>
        </div>
        <div style="text-align:center;flex:1;padding-left:12px;">
          <div style="font-size:12px;color:#cbd5e1;text-transform:uppercase;letter-spacing:0.06em;">Confidence Score</div>
          <div style="font-size:26px;font-weight:800;color:{accent};margin-top:6px;">{confidence:.2f} <span style="font-size:18px;">({pct})</span></div>
        </div>
      </div>
      <div style="margin-top:12px;background:#0a1120;border:1px solid #1e293b;border-radius:10px;padding:10px 12px;font-size:13px;color:#cbd5e1;">
        <div>
          <span style="color:#14f1d9;font-weight:700;">&#9432;</span>
          <strong>{model_name}</strong> (<code>{model_key}</code>) predicts
          <strong style="color:{accent};">{html_lib.escape(sentiment)}</strong> sentiment with
          <strong>{confidence * 100:.1f}%</strong> confidence.
        </div>
        <div style="margin-top:6px;font-size:12px;color:#94a3b8;">
          Inference Time: <strong style="color:#14f1d9;">{inference_ms:.2f} ms</strong>
          &nbsp;|&nbsp; P(Negative): <strong>{prob_neg:.4f}</strong>
          &nbsp;|&nbsp; P(Positive): <strong>{prob_pos:.4f}</strong>
        </div>
      </div>
    </div>
    """


def make_comparison_fig(metric_name: str = "F1-Score"):
    alias_map = {
        "Training Time (s)": "Training Time (seconds)",
        "Inference (ms/sample)": "Inference Time (ms/sample)",
        "Parameters (M)": "Total Parameters (M)",
    }
    resolved = alias_map.get(metric_name, metric_name)
    return build_metric_chart(
        resolved,
        results_dir=RESULTS_DIR,
        models_dir=MODELS_DIR,
        figsize=(6.8, 3.8),
    )


def make_cm_fig_and_summary(model_key: Optional[str] = None):
    res = load_all_results()
    short_by_key = {k: s for k, _, s in MODEL_ORDER}
    full_by_key = {k: fn for k, fn, _ in MODEL_ORDER}

    if model_key is None:
        if not res:
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            ax.text(0.5, 0.5, "No evaluated models yet", ha="center", va="center", color="#94a3b8")
            ax.set_axis_off()
            return fig, "No evaluated results available."
        fair_keys = [k for k, v in res.items() if not v.get("cpu_fallback_active")]
        pool = fair_keys if fair_keys else list(res.keys())
        model_key = max(pool, key=lambda k: res[k]["test_metrics"]["f1"])

    if model_key not in res:
        probe = load_probe_result(model_key)
        if probe and probe.get("confusion_matrix"):
            cm_arr = np.array(probe["confusion_matrix"])
            tn, fp = int(cm_arr[0, 0]), int(cm_arr[0, 1])
            fn, tp = int(cm_arr[1, 0]), int(cm_arr[1, 1])
            n_eval = int(probe.get("evaluation_samples", int(cm_arr.sum())))
            acc_p = float(probe.get("accuracy") or (tn + tp) / max(n_eval, 1))
            prec_p = float(probe.get("precision") or tp / max(tp + fp, 1))
            rec_p = float(probe.get("recall") or tp / max(tp + fn, 1))
            f1_p = float(probe.get("f1") or (2 * prec_p * rec_p / max(prec_p + rec_p, 1e-12)))
            short_lbl = str(probe.get("short_name") or short_by_key.get(model_key, model_key))
            disp_lbl = str(probe.get("display_name") or full_by_key.get(model_key, model_key))
            is_full_ft = bool(probe.get("is_full"))
            scope_title = "Full Fair Split (24,676)" if is_full_ft else f"{n_eval}-Review CPU Probe (SEED=42)"
            scope_note = (
                "Full fair test split (24,676 reviews — 08 Bonus)"
                if is_full_ft
                else f"Saved Checkpoint Probe ({n_eval} stratified reviews, SEED=42)"
            )
            accent_col = "#10b981" if is_full_ft else "#38bdf8"
            fig, ax = plt.subplots(figsize=(4.4, 3.3))
            sns.heatmap(
                cm_arr,
                annot=True,
                fmt=",d",
                cmap="YlGnBu",
                cbar=False,
                xticklabels=["Negative (0)", "Positive (1)"],
                yticklabels=["Negative (0)", "Positive (1)"],
                ax=ax,
                annot_kws={"size": 11, "weight": "bold"},
            )
            ax.set_title(f"{short_lbl}\n{scope_title}", fontsize=9.8, fontweight="bold", color="#f8fafc")
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            plt.tight_layout()
            probe_html = f"""
            <div style="background:#0a1120;border:1px solid {accent_col};border-radius:8px;padding:7px 10px;font-size:12px;color:#e2e8f0;margin-bottom:6px;">
              <div><strong>Model:</strong> {html_lib.escape(disp_lbl)} &nbsp;|&nbsp; <span style="color:{accent_col};">{html_lib.escape(scope_note)}</span></div>
              <div style="margin-top:3px;font-size:11.5px;color:#94a3b8;">
                Evaluated Reviews: <strong>{n_eval:,}</strong> (real model weights; separate from full 24,676 fair comparison)
              </div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px;">
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TP</div><div style="font-size:14px;font-weight:800;color:#10b981;">{tp:,}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TN</div><div style="font-size:14px;font-weight:800;color:#14f1d9;">{tn:,}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FP</div><div style="font-size:14px;font-weight:800;color:#f87171;">{fp:,}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FN</div><div style="font-size:14px;font-weight:800;color:#f87171;">{fn:,}</div></div>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px;">
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;"><div style="font-size:11px;color:#94a3b8;">Accuracy</div><div style="font-size:17px;font-weight:800;color:#14f1d9;">{acc_p:.4f}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;"><div style="font-size:11px;color:#94a3b8;">Precision</div><div style="font-size:17px;font-weight:800;color:#14f1d9;">{prec_p:.4f}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;"><div style="font-size:11px;color:#94a3b8;">Recall</div><div style="font-size:17px;font-weight:800;color:#14f1d9;">{rec_p:.4f}</div></div>
              <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;"><div style="font-size:11px;color:#94a3b8;">F1-Score</div><div style="font-size:17px;font-weight:800;color:#10b981;">{f1_p:.4f}</div></div>
            </div>
            """
            return fig, probe_html

        short = short_by_key.get(model_key, model_key)
        full_name = full_by_key.get(model_key, model_key)
        comp_df = build_comparison_dataframe(results_dir=RESULTS_DIR, models_dir=MODELS_DIR)
        row_matches = comp_df[comp_df["Model Key"] == model_key]
        eval_st = str(row_matches.iloc[0]["Evaluation Status"]) if not row_matches.empty else "Benchmark Pending"
        size_mb = row_matches.iloc[0]["Model Size (MB)"] if not row_matches.empty else None
        params_val = row_matches.iloc[0]["Total Parameters"] if not row_matches.empty else None
        size_txt = f"{float(size_mb):.2f} MB" if size_mb is not None and pd.notna(size_mb) else "Awaiting Weights"
        params_txt = f"{int(params_val):,}" if params_val is not None and pd.notna(params_val) else "Awaiting Weights"

        fig, ax = plt.subplots(figsize=(4.4, 3.3))
        ax.set_facecolor("#101a2e")
        for x0, y0, txt, col in [
            (0, 1, "TN\n(Pending)", "#0f2942"),
            (1, 1, "FP\n(Pending)", "#17253d"),
            (0, 0, "FN\n(Pending)", "#17253d"),
            (1, 0, "TP\n(Pending)", "#0f2942"),
        ]:
            ax.add_patch(plt.Rectangle((x0, y0), 1, 1, facecolor=col, edgecolor="#38bdf8", linewidth=1.1))
            ax.text(x0 + 0.5, y0 + 0.5, txt, ha="center", va="center", color="#cbd5e1", fontsize=9.5, fontweight="bold")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(["Negative (0)", "Positive (1)"])
        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(["Positive (1)", "Negative (0)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title(f"{short} — Illustrative Template\n({eval_st})", fontsize=9.6, fontweight="bold", color="#f8fafc")
        plt.tight_layout()
        pending_html = f"""
        <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px 10px;font-size:12px;color:#e2e8f0;margin-bottom:6px;">
          <div><strong>Selected Model:</strong> {html_lib.escape(full_name)}</div>
          <div style="margin-top:3px;font-size:11.5px;color:#94a3b8;">
            Status: <strong>{html_lib.escape(eval_st)}</strong> | Size: <strong>{size_txt}</strong> | Parameters: <strong>{params_txt}</strong>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px;">
          <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:7px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TP</div><div style="font-size:13px;font-weight:700;color:#94a3b8;">Pending</div></div>
          <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:7px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TN</div><div style="font-size:13px;font-weight:700;color:#94a3b8;">Pending</div></div>
          <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:7px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FP</div><div style="font-size:13px;font-weight:700;color:#94a3b8;">Pending</div></div>
          <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:7px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FN</div><div style="font-size:13px;font-weight:700;color:#94a3b8;">Pending</div></div>
        </div>
        """
        return fig, pending_html

    r = res[model_key]
    cm_arr = np.array(r["confusion_matrix"])
    tn, fp = int(cm_arr[0, 0]), int(cm_arr[0, 1])
    fn, tp = int(cm_arr[1, 0]), int(cm_arr[1, 1])
    tm = r["test_metrics"]
    ds = r.get("dataset_info", {})
    n_train = int(ds.get("train", {}).get("total", 0))
    n_val = int(ds.get("val", {}).get("total", 0))
    n_test = int(ds.get("test", {}).get("total", int(cm_arr.sum())))
    scope_label = str(r.get("evaluation_scope", f"Full Fair Test Split ({n_test:,} reviews)"))
    scope_color = "#10b981"
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt=",d",
        cmap="YlGnBu",
        cbar=False,
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix ({r['short_name']})", fontsize=10.5, fontweight="bold", color="#f8fafc")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()

    metrics_html = f"""
    <div style="background:#0a1120;border:1px solid {scope_color};border-radius:8px;padding:7px 10px;font-size:12px;color:#e2e8f0;margin-bottom:6px;">
      <div><strong>Model:</strong> {html_lib.escape(str(r.get('display_name', r['short_name'])))} &nbsp;|&nbsp; <span style="color:{scope_color};">{html_lib.escape(scope_label)}</span></div>
      <div style="margin-top:3px;font-size:11.5px;color:#94a3b8;">
        Dataset Sizes &rarr; Train: <strong>{n_train:,}</strong> | Val: <strong>{n_val:,}</strong> | Test Evaluated: <strong>{n_test:,}</strong>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px;">
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TP</div><div style="font-size:14px;font-weight:800;color:#10b981;">{tp:,}</div></div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">TN</div><div style="font-size:14px;font-weight:800;color:#14f1d9;">{tn:,}</div></div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FP</div><div style="font-size:14px;font-weight:800;color:#f87171;">{fp:,}</div></div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:6px;text-align:center;"><div style="font-size:10.5px;color:#94a3b8;">FN</div><div style="font-size:14px;font-weight:800;color:#f87171;">{fn:,}</div></div>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px;">
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;">
        <div style="font-size:11px;color:#94a3b8;">Accuracy</div>
        <div style="font-size:17px;font-weight:800;color:#14f1d9;">{tm['accuracy']:.4f}</div>
      </div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;">
        <div style="font-size:11px;color:#94a3b8;">Precision</div>
        <div style="font-size:17px;font-weight:800;color:#14f1d9;">{tm['precision']:.4f}</div>
      </div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;">
        <div style="font-size:11px;color:#94a3b8;">Recall</div>
        <div style="font-size:17px;font-weight:800;color:#14f1d9;">{tm['recall']:.4f}</div>
      </div>
      <div style="background:#0a1120;border:1px solid #1e3a5f;border-radius:8px;padding:8px;text-align:center;">
        <div style="font-size:11px;color:#94a3b8;">F1-Score</div>
        <div style="font-size:17px;font-weight:800;color:#10b981;">{tm['f1']:.4f}</div>
      </div>
    </div>
    """
    return fig, metrics_html


def build_lora_comparison_view() -> tuple[str, list[list[Any]], Any]:
    """Build LoRA vs Full Fine-Tuning summary card, comparison table rows, and parameter chart."""
    cfg_path = LORA_COMP_DIR / "configs" / "lora_config.json"
    metrics_path = LORA_COMP_DIR / "metrics" / "lora_vs_full_comparison.json"

    cfg_data: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg_data = {}

    metrics_data: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics_data = {}

    full_tp = int(cfg_data.get("full_trainable_params", 66955010))
    lora_tp = int(cfg_data.get("lora_trainable_params", 887042))
    red_pct = float(cfg_data.get("trainable_parameter_reduction_pct", 98.68))
    lora_cfg_txt = (
        f"r={cfg_data.get('r', 8)}, alpha={cfg_data.get('lora_alpha', 16)}, "
        f"dropout={cfg_data.get('lora_dropout', 0.1)}, "
        f"targets={cfg_data.get('target_modules', ['q_lin', 'k_lin', 'v_lin', 'out_lin'])}"
    )

    if metrics_data and "full_finetuned" in metrics_data and "lora_finetuned" in metrics_data:
        fa = metrics_data["full_finetuned"]
        fb = metrics_data["lora_finetuned"]
        stor_red = metrics_data.get("storage_reduction_pct", "Unavailable")
        summary_html = (
            "<div style='background:#0a1120;border:1px solid #10b981;border-radius:12px;padding:12px;font-size:13px;color:#e2e8f0;'>"
            f"<strong>Verified Colab GPU Comparison (DistilBERT):</strong> {html_lib.escape(lora_cfg_txt)}<br>"
            f"Trainable Parameter Reduction: <strong style='color:#14f1d9;'>{red_pct:.2f}%</strong> ({full_tp:,} &rarr; {lora_tp:,}) "
            f"| Adapter Storage Reduction: <strong style='color:#10b981;'>{stor_red}%</strong>"
            "</div>"
        )
        rows = [
            ["Accuracy", fa.get("accuracy", "Pending"), fb.get("accuracy", "Pending")],
            ["Precision", fa.get("precision", "Pending"), fb.get("precision", "Pending")],
            ["Recall", fa.get("recall", "Pending"), fb.get("recall", "Pending")],
            ["F1-Score", fa.get("f1", "Pending"), fb.get("f1", "Pending")],
            ["Training Time (s)", fa.get("training_time_sec", "Pending"), fb.get("training_time_sec", "Pending")],
            ["Inference (ms/sample)", fa.get("inference_ms_per_sample", "Pending"), fb.get("inference_ms_per_sample", "Pending")],
            ["Model / Adapter Size (MB)", fa.get("model_size_mb", "Pending"), fb.get("adapter_size_mb", fb.get("model_size_mb", "Pending"))],
            ["Total Parameters", f"{int(fa.get('total_params', full_tp)):,}", f"{int(fb.get('total_params', lora_tp)):,}"],
            ["Trainable Parameters", f"{int(fa.get('trainable_params', full_tp)):,}", f"{int(fb.get('trainable_params', lora_tp)):,}"],
        ]
    else:
        summary_html = (
            "<div style='background:#0a1120;border:1px solid #1e3a5f;border-radius:12px;padding:12px;font-size:13px;color:#cbd5e1;'>"
            f"<strong>PEFT LoRA Architecture Verified on DistilBERT:</strong> <code>{html_lib.escape(lora_cfg_txt)}</code><br>"
            f"Verified Trainable Parameter Reduction: <strong style='color:#14f1d9;'>{red_pct:.2f}%</strong> "
            f"(<code>{full_tp:,}</code> &rarr; <code>{lora_tp:,}</code> trainable params). "
            "Full 3-epoch Colab T4 training metrics populate automatically once <code>notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb</code> completes."
            "</div>"
        )
        distil_res = load_all_results().get("distilbert", {})
        distil_tm = distil_res.get("test_metrics", {})
        rows = [
            ["Accuracy", round(float(distil_tm["accuracy"]), 4) if distil_tm.get("accuracy") else "Pending Colab GPU", "Pending Colab GPU"],
            ["Precision", round(float(distil_tm["precision"]), 4) if distil_tm.get("precision") else "Pending Colab GPU", "Pending Colab GPU"],
            ["Recall", round(float(distil_tm["recall"]), 4) if distil_tm.get("recall") else "Pending Colab GPU", "Pending Colab GPU"],
            ["F1-Score", round(float(distil_tm["f1"]), 4) if distil_tm.get("f1") else "Pending Colab GPU", "Pending Colab GPU"],
            ["Training Time (s)", distil_res.get("training_time_sec", "Pending Colab GPU"), "Pending Colab GPU"],
            ["Inference (ms/sample)", distil_res.get("inference_ms_per_sample", "Pending Colab GPU"), "Pending Colab GPU"],
            ["Saved Weights Size (MB)", distil_res.get("model_size_mb", 256.11), "Pending Colab GPU (~3.40 MB adapter verified)"],
            ["Total Parameters", f"{full_tp:,}", f"{int(cfg_data.get('lora_total_params', 67842052)):,}"],
            ["Trainable Parameters", f"{full_tp:,}", f"{lora_tp:,} ({red_pct:.2f}% reduction)"],
        ]

    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    bars = ax.bar(
        ["Full Fine-Tuning", "LoRA (PEFT)"],
        [full_tp / 1e6, lora_tp / 1e6],
        color=["#6366f1", "#14f1d9"],
        width=0.5,
    )
    ax.set_title("DistilBERT Trainable Parameters (Millions)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax.set_ylabel("Trainable Params (M)")
    ax.set_ylim(0, max(full_tp / 1e6 * 1.18, 1.0))
    ax.grid(axis="y", alpha=0.25)
    for b, raw_v in zip(bars, [full_tp, lora_tp]):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            (raw_v / 1e6) + 1.5,
            f"{raw_v:,}",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.tight_layout()
    return summary_html, rows, fig


def make_lime_fig(
    weights_list: list[dict[str, Any]],
    title: str = "Why did the model make this prediction?",
    empty_message: str = "See Explainability tab for LIME word weights",
):
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    if not weights_list:
        ax.text(0.5, 0.5, empty_message, ha="center", va="center", color="#94a3b8", wrap=True)
        ax.set_axis_off()
        plt.tight_layout()
        return fig
    top = weights_list[:8]
    words = [w["word"] for w in reversed(top)]
    vals = [float(w["weight"]) for w in reversed(top)]
    cols = ["#10b981" if v > 0 else "#ef4444" for v in vals]
    bars = ax.barh(words, vals, color=cols, height=0.6)
    ax.axvline(0, color="#94a3b8", linewidth=0.9)
    max_abs = max((abs(v) for v in vals), default=0.05)
    max_abs = max(max_abs, 0.01)
    ax.set_xlim(-max_abs * 1.38, max_abs * 1.38)
    ax.set_title(title, fontsize=9.6, fontweight="bold", color="#f8fafc", pad=8)
    ax.set_xlabel("LIME Weight (+ Positive / - Negative)")
    ax.grid(axis="x", alpha=0.25)
    offset_mag = max_abs * 0.04
    for b, v in zip(bars, vals):
        offset = offset_mag if v >= 0 else -offset_mag
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            b.get_y() + b.get_height() / 2,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            color="#e2e8f0",
            fontsize=8.2,
            fontweight="bold",
        )
    plt.tight_layout(pad=0.9)
    return fig


def make_saved_lime_for_model(model_key: Optional[str]):
    """Build a LIME reference figure for ``model_key`` without reusing another model's chart."""
    all_res = load_all_results()
    short = dict((k, s) for k, _, s in MODEL_ORDER).get(model_key or "", model_key or "Selected Model")
    if model_key and model_key in all_res and all_res[model_key].get("lime_examples"):
        lex = all_res[model_key]["lime_examples"][0]
        short = all_res[model_key].get("short_name", short)
        return make_lime_fig(
            lex.get("weights", []),
            title=f"LIME ({short})\n{lex.get('category', '')}",
        )
    return make_lime_fig(
        [],
        empty_message=(
            f"Click Analyze / Run Live LIME to compute\nword attributions for {short}."
        ),
    )


def _saved_lime_detail_for_model(model_key: Optional[str]) -> str:
    all_res = load_all_results()
    short = dict((k, s) for k, _, s in MODEL_ORDER).get(model_key or "", model_key or "Selected Model")
    if model_key and model_key in all_res and all_res[model_key].get("lime_examples"):
        lex = all_res[model_key]["lime_examples"][0]
        return (
            "<div style='background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;"
            "padding:10px 12px;font-size:12.5px;color:#cbd5e1;'>"
            f"<strong>Saved LIME Reference ({html_lib.escape(all_res[model_key]['short_name'])}):</strong> "
            f"{html_lib.escape(lex['category'])} | True: {html_lib.escape(lex['true_label'])} | "
            f"Pred: {html_lib.escape(lex['pred_label'])} ({lex['confidence']:.2%})<br>"
            f"<em>{html_lib.escape(lex['text_snippet'])}</em></div>"
        )
    return (
        "<div style='background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;"
        "padding:10px 12px;font-size:12.5px;color:#94a3b8;'>"
        f"Click <strong>Analyze</strong> or <strong>Run Live LIME Explanation</strong> to compute attributions for <strong>{html_lib.escape(short)}</strong>."
        "</div>"
    )


def run_api_prediction(
    review_text: str,
    model_key: Optional[str],
    client: SentimentAPIClient,
    compute_live_lime: bool = True,
) -> tuple[str, Any, str]:
    """Call FastAPI POST /predict (and POST /explain when supported) and format UI outputs."""
    if not model_key:
        err = "No model is selected. Ensure the FastAPI backend is running and click Refresh Models."
        return format_error_card_html(err), make_saved_lime_for_model(None), ""

    if not str(review_text or "").strip():
        return (
            format_error_card_html("Please enter a non-empty English movie review."),
            make_saved_lime_for_model(model_key),
            "",
        )

    api_res = client.predict(review_text, model_key)
    if not api_res.ok or not api_res.data:
        return (
            format_error_card_html(api_res.error or "Prediction request failed."),
            make_lime_fig(
                [],
                empty_message="Prediction unavailable for the selected model.",
            ),
            "",
        )

    pred = api_res.data
    card_html = format_prediction_card_html(pred)

    short_label = dict((k, s) for k, _, s in MODEL_ORDER).get(model_key, model_key)
    if compute_live_lime:
        exp_res = client.explain(review_text, model_key, num_features=8)
        if exp_res.ok and exp_res.data and exp_res.data.get("weights"):
            weights = exp_res.data["weights"]
            explain_ms = float(exp_res.data.get("explain_ms", 0.0))
            num_samples = int(exp_res.data.get("num_samples", 0))
            lime_fig = make_lime_fig(
                weights,
                title=f"Live LIME ({short_label}): {pred.get('sentiment', '')}",
            )
            top_words = ", ".join(
                f"{html_lib.escape(str(w['word']))} ({float(w['weight']):+.4f})"
                for w in weights[:5]
            )
            detail_html = (
                "<div style='background:#0a1120;border:1px solid #10b981;border-radius:10px;"
                "padding:10px 12px;font-size:12.5px;color:#cbd5e1;'>"
                f"<strong>Live LIME Explanation ({html_lib.escape(short_label)}):</strong> "
                f"Generated in <strong>{explain_ms:.0f} ms</strong> ({num_samples} perturbations).<br>"
                f"Top contributors: <code>{top_words}</code></div>"
            )
            return card_html, lime_fig, detail_html

    lime_fig = make_saved_lime_for_model(model_key)
    detail_html = _saved_lime_detail_for_model(model_key)

    return card_html, lime_fig, detail_html


def build_gradio_app(api_client: Optional[SentimentAPIClient] = None) -> gr.Blocks:
    """Build the dark cinematic Gradio Blocks UI wired to FastAPI."""
    client = api_client or SentimentAPIClient()
    all_res = load_all_results()

    init_choices, default_model, init_meta, init_api_err = fetch_model_catalog(
        client, include_unavailable=True
    )
    meta_state_cache: dict[str, dict[str, Any]] = dict(init_meta)
    live_models_count = sum(1 for m in init_meta.values() if m.get("available", True))

    summary_path = DATA_SPLITS_DIR / "split_summary.json"
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as _f:
            n_clean_reviews = int(json.load(_f)["clean_total"])
    else:
        n_clean_reviews = 0

    n_executed = len(all_res)
    if all_res:
        fair_keys = [k for k, v in all_res.items() if not v.get("cpu_fallback_active")]
        pool = fair_keys if fair_keys else list(all_res.keys())
        best_key = max(pool, key=lambda k: all_res[k]["test_metrics"]["f1"])
        best_name = all_res[best_key]["short_name"]
        best_f1 = float(all_res[best_key]["test_metrics"]["f1"])
    else:
        best_key = "tfidf_logreg"
        best_name = "Not trained yet"
        best_f1 = 0.0

    sample_review = (
        "This movie was absolutely wonderful! The story was engaging, the acting was superb, "
        "and I really enjoyed every minute of it."
    )
    neg_sample_review = (
        "Worst movie ever made. Boring plot, terrible acting, and a complete waste of time and money. "
        "I regretted every single minute."
    )

    init_notice_html = format_model_notice_html(
        default_model, meta_state_cache, api_error=init_api_err, api_url=client.base_url
    )
    if default_model and not init_api_err and meta_state_cache.get(default_model, {}).get("available", True):
        init_pred_html, init_lime_fig, init_detail_html = run_api_prediction(
            sample_review, default_model, client, compute_live_lime=False
        )
    else:
        init_pred_html = format_error_card_html(
            init_api_err or "FastAPI backend is not reachable yet. Start the API and click Refresh Models."
        )
        init_lime_fig = make_saved_lime_for_model(best_key)
        init_detail_html = ""

    init_cm_fig, init_cm_metrics_html = make_cm_fig_and_summary(default_model or best_key)
    init_comp_fig = make_comparison_fig("F1-Score")
    init_status_html = build_dashboard_status_html(
        client, meta_state_cache, api_error=init_api_err, n_clean_reviews=n_clean_reviews
    )

    comp_rows = get_comparison_table_rows()
    comp_headers = list(COMPARISON_TABLE_HEADERS)

    header_html = f"""
    <div style="background:linear-gradient(90deg,#081224,#0e243d,#081224);border:1px solid #1e3a5f;border-radius:16px;padding:14px 20px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
      <div style="display:flex;align-items:center;gap:10px;">
        <span style="font-size:26px;">&#127891;</span>
        <div>
          <div style="font-weight:800;font-size:15px;color:#f8fafc;">AI Final Project</div>
          <div style="font-size:12px;color:#14f1d9;">NLP – Text Classification</div>
        </div>
      </div>
      <div style="text-align:center;">
        <div style="font-size:28px;font-weight:900;letter-spacing:-0.02em;color:#ffffff;">
          &#127916; English Sentiment <span style="color:#14f1d9;">Analysis</span>
        </div>
        <div style="font-size:13px;color:#cbd5e1;">Classifying Movie Reviews as Positive or Negative</div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;background:#0a1120;border:1px solid #1e3a5f;border-radius:12px;padding:8px 14px;">
        <span style="background:#f5c518;color:#000;font-weight:900;padding:4px 8px;border-radius:6px;font-size:13px;">IMDB</span>
        <div>
          <div style="font-weight:700;font-size:13px;color:#f8fafc;">IMDB 50K Dataset</div>
          <div style="font-size:11px;color:#94a3b8;">{n_clean_reviews:,} clean reviews | Best: {html_lib.escape(best_name)} ({best_f1:.2%})</div>
        </div>
      </div>
    </div>
    """

    pipeline_html = f"""
    <div style="background:#0d1526;border:1px solid #1e3a5f;border-radius:14px;padding:12px 16px;margin-top:8px;">
      <div style="font-size:13px;font-weight:700;color:#14f1d9;margin-bottom:8px;">&#9881; Project Pipeline &amp; Technologies Actually Used</div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;font-size:12px;">
        <span style="background:#0f243e;border:1px solid #14f1d9;border-radius:8px;padding:6px 10px;">1. IMDB 50K Dataset</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #1e3a5f;border-radius:8px;padding:6px 10px;">2. Cleaning &amp; EDA</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #1e3a5f;border-radius:8px;padding:6px 10px;">3. TF-IDF + LR Baseline</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #1e3a5f;border-radius:8px;padding:6px 10px;">4. 7 Transformers + LoRA</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #1e3a5f;border-radius:8px;padding:6px 10px;">5. Evaluation</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #1e3a5f;border-radius:8px;padding:6px 10px;">6. FastAPI Backend</span>
        <span>&#8594;</span>
        <span style="background:#0f243e;border:1px solid #10b981;border-radius:8px;padding:6px 10px;">7. Gradio GUI</span>
      </div>
      <div style="margin-top:10px;font-size:12px;color:#94a3b8;">
        <strong style="color:#e2e8f0;">Tech Stack:</strong> Python &bull; FastAPI &amp; Uvicorn ({html_lib.escape(client.base_url)}) &bull; Hugging Face Transformers &amp; Datasets &bull; PyTorch &bull; Scikit-learn &bull; LIME &bull; Gradio &bull; Matplotlib &amp; Seaborn
      </div>
    </div>
    """

    blocks_kwargs: dict[str, Any] = {"title": "English Sentiment Analysis"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(header_html)

        with gr.Row():
            with gr.Column(scale=1, min_width=190):
                nav = gr.Radio(
                    choices=[
                        "Home",
                        "Try the Model",
                        "Model Comparison",
                        "Evaluation",
                        "Explainability",
                        "LoRA vs Full FT",
                        "About Project",
                    ],
                    value="Home",
                    label="Navigation",
                    elem_classes=["nav-radio"],
                )
                refresh_btn = gr.Button("Refresh Models & Status")
                sidebar_status_html = gr.HTML(value=init_status_html)

            with gr.Column(scale=5):
                # --- SECTION A: HOME DASHBOARD ---
                with gr.Group(visible=True) as sec_home:
                    with gr.Row():
                        with gr.Column(scale=3, elem_classes=["dark-card"]):
                            gr.Markdown(
                                "### &#127916; Try the Sentiment Analysis System\n"
                                "Enter a movie review, choose an available model from the FastAPI backend, "
                                "and classify it as Positive or Negative."
                            )
                            home_review = gr.Textbox(
                                value=sample_review,
                                lines=4,
                                label="Movie Review",
                                placeholder="Type or paste an English movie review...",
                            )
                            with gr.Row():
                                home_model = gr.Dropdown(
                                    choices=init_choices,
                                    value=default_model,
                                    label="Select Model",
                                    scale=3,
                                )
                                home_btn = gr.Button("▶ Analyze", elem_classes=["analyze-btn"], scale=1)
                            with gr.Row():
                                home_pos_preset_btn = gr.Button("Positive Sample", size="sm")
                                home_neg_preset_btn = gr.Button("Negative Sample", size="sm")
                            home_model_notice = gr.HTML(value=init_notice_html)
                        with gr.Column(scale=2):
                            home_pred_html = gr.HTML(value=init_pred_html)

                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["dark-card"]):
                            home_metric_radio = gr.Radio(
                                choices=["F1-Score", "Accuracy", "Precision", "Recall"],
                                value="F1-Score",
                                label="Comparison Metric",
                            )
                            home_comp_plot = gr.Plot(value=init_comp_fig, show_label=False)
                        with gr.Column(scale=1, elem_classes=["dark-card"]):
                            home_cm_plot = gr.Plot(value=init_cm_fig, show_label=False)
                            home_cm_metrics = gr.HTML(value=init_cm_metrics_html)
                        with gr.Column(scale=1, elem_classes=["dark-card"]):
                            home_lime_plot = gr.Plot(value=init_lime_fig, show_label=False)

                    gr.HTML(
                        "<div style='margin-top:8px;padding:6px 4px;'>"
                        "<div style='font-size:17px;font-weight:800;color:#f8fafc;'>&#128202; All Models — Confusion Matrices, ROC/PR Curves &amp; LIME Visualizations</div>"
                        "<div style='font-size:12.5px;color:#94a3b8;margin-top:2px;'>Full 24,676-review evaluations (<code>docs/figures/</code>), real 250-review stratified CPU probes (<code>artifacts/supplemental_eval/</code>), and labeled illustrative templates for missing weights.</div>"
                        "</div>"
                    )
                    _gallery_entries = get_homepage_visual_gallery_entries()
                    _evaluated_entries = [g for g in _gallery_entries if g["evaluated"] and g["cm_path"]]
                    _pending_entries = [g for g in _gallery_entries if not (g["evaluated"] and g["cm_path"])]
                    _supp_manifest = load_supplemental_manifest()
                    _full_ft_probe = load_probe_result("distilbert_full_ft")
                    if _full_ft_probe:
                        _ft_cm = _full_ft_probe.get("confusion_matrix") or [[0, 0], [0, 0]]
                        _ft_supp = _supp_manifest.get("models", {}).get("distilbert_full_ft", {})
                        _ft_cm_p, _ = get_eval_figure_paths("distilbert_full_ft")
                        _ft_roc_p, _ft_pr_p, _ft_train_p, _ = get_eval_curve_paths("distilbert_full_ft")
                        _pending_entries.append(
                            {
                                "key": "distilbert_full_ft",
                                "display_name": "DistilBERT Full Fine-Tuning (08 Bonus)",
                                "evaluated": False,
                                "is_probe": False,
                                "is_illustrative": False,
                                "status": "Colab T4 Full Test + Probe Curves",
                                "provenance": "Full 24,676-review CM (Colab 08) & 250-review ROC/PR probe",
                                "training_status": "Trained (Colab T4, 3 epochs)",
                                "accuracy": _full_ft_probe.get("accuracy"),
                                "f1": _full_ft_probe.get("f1"),
                                "auroc": _ft_supp.get("auroc_probe"),
                                "tp": int(_ft_cm[1][1]),
                                "tn": int(_ft_cm[0][0]),
                                "fp": int(_ft_cm[0][1]),
                                "fn": int(_ft_cm[1][0]),
                                "size_mb": 256.11,
                                "total_params": 66955010,
                                "cm_path": _ft_cm_p,
                                "lime_path": None,
                                "roc_path": _ft_roc_p,
                                "pr_path": _ft_pr_p,
                                "training_curve_path": _ft_train_p,
                            }
                        )

                    for _g in _evaluated_entries:
                        with gr.Group(elem_classes=["dark-card"]):
                            _auroc_seg = (
                                f" &nbsp;|&nbsp; AUROC: <strong style='color:#38bdf8;'>{_g['auroc']:.4f}</strong>"
                                if _g.get("auroc") is not None
                                else ""
                            )
                            gr.HTML(
                                "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;"
                                "background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;padding:8px 12px;margin-bottom:8px;color:#e2e8f0;font-size:13px;'>"
                                f"<div><strong style='color:#14f1d9;font-size:14px;'>{html_lib.escape(_g['display_name'])}</strong>"
                                " <span style='color:#10b981;font-size:11.5px;margin-left:6px;'>[Full Test: 24,676 reviews]</span></div>"
                                f"<div style='color:#cbd5e1;'>Accuracy: <strong style='color:#14f1d9;'>{_g['accuracy']:.4f}</strong> &nbsp;|&nbsp; "
                                f"F1-Score: <strong style='color:#10b981;'>{_g['f1']:.4f}</strong>{_auroc_seg} &nbsp;|&nbsp; "
                                f"TP <strong>{_g['tp']:,}</strong> · TN <strong>{_g['tn']:,}</strong> · FP <strong>{_g['fp']:,}</strong> · FN <strong>{_g['fn']:,}</strong></div>"
                                "</div>"
                            )
                            with gr.Row(equal_height=False):
                                gr.Image(
                                    value=_g["cm_path"],
                                    type="filepath",
                                    show_label=False,
                                    interactive=False,
                                    buttons=[],
                                    elem_classes=["full-figure-img"],
                                    scale=2,
                                )
                                gr.Image(
                                    value=_g["lime_path"],
                                    type="filepath",
                                    show_label=False,
                                    interactive=False,
                                    buttons=[],
                                    elem_classes=["full-figure-img"],
                                    scale=3,
                                )
                            _extra_imgs = [
                                p
                                for p in (_g.get("roc_path"), _g.get("pr_path"), _g.get("training_curve_path"))
                                if p
                            ]
                            if _extra_imgs:
                                with gr.Row(equal_height=False):
                                    for _ep in _extra_imgs:
                                        gr.Image(
                                            value=_ep,
                                            type="filepath",
                                            show_label=False,
                                            interactive=False,
                                            buttons=[],
                                            elem_classes=["full-figure-img"],
                                        )

                    if _pending_entries:
                        gr.HTML(
                            "<div style='margin-top:6px;padding:4px 4px;'>"
                            "<div style='font-size:16px;font-weight:700;color:#f8fafc;'>&#128269; Supplemental Real Probes, Bonus Comparison &amp; Illustrative Visuals</div>"
                            "<div style='font-size:12px;color:#94a3b8;margin-top:2px;'>Real 250-review stratified CPU probe visuals for locally saved weights lacking 24,676-review GPU runs, plus labeled illustrative templates for DeBERTa (weights awaiting Colab download).</div>"
                            "</div>"
                        )
                        for pg in _pending_entries:
                            with gr.Group(elem_classes=["dark-card"]):
                                _badge_col = "#f59e0b" if pg.get("is_illustrative") else "#38bdf8"
                                if pg.get("is_illustrative"):
                                    _metric_hdr = (
                                        "<span style='color:#fbbf24;'>Illustrative Template Only — Local Weights Missing</span>"
                                    )
                                elif pg.get("accuracy") is not None and pg.get("tp") is not None:
                                    _au_str = (
                                        f" &nbsp;|&nbsp; AUROC: <strong style='color:#38bdf8;'>{pg['auroc']:.4f}</strong>"
                                        if pg.get("auroc") is not None
                                        else ""
                                    )
                                    _metric_hdr = (
                                        f"Acc: <strong style='color:#14f1d9;'>{pg['accuracy']:.4f}</strong> &nbsp;|&nbsp; "
                                        f"F1: <strong style='color:#10b981;'>{pg['f1']:.4f}</strong>{_au_str} &nbsp;|&nbsp; "
                                        f"TP <strong>{pg['tp']:,}</strong> · TN <strong>{pg['tn']:,}</strong> · FP <strong>{pg['fp']:,}</strong> · FN <strong>{pg['fn']:,}</strong>"
                                    )
                                else:
                                    _metric_hdr = html_lib.escape(pg["status"])
                                gr.HTML(
                                    "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;"
                                    "background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;padding:8px 12px;margin-bottom:8px;color:#e2e8f0;font-size:12.5px;'>"
                                    f"<div><strong style='color:#38bdf8;font-size:14px;'>{html_lib.escape(pg['display_name'])}</strong>"
                                    f" <span style='color:{_badge_col};font-size:11.5px;margin-left:6px;'>[{html_lib.escape(pg.get('provenance') or pg['status'])}]</span></div>"
                                    f"<div style='color:#cbd5e1;'>{_metric_hdr}</div>"
                                    "</div>"
                                )
                                _pg_top = [p for p in (pg.get("cm_path"), pg.get("lime_path")) if p]
                                if _pg_top:
                                    with gr.Row(equal_height=False):
                                        if pg.get("cm_path"):
                                            gr.Image(
                                                value=pg["cm_path"],
                                                type="filepath",
                                                show_label=False,
                                                interactive=False,
                                                buttons=[],
                                                elem_classes=["full-figure-img"],
                                                scale=2,
                                            )
                                        if pg.get("lime_path"):
                                            gr.Image(
                                                value=pg["lime_path"],
                                                type="filepath",
                                                show_label=False,
                                                interactive=False,
                                                buttons=[],
                                                elem_classes=["full-figure-img"],
                                                scale=3,
                                            )
                                _pg_curves = [p for p in (pg.get("roc_path"), pg.get("pr_path")) if p]
                                if _pg_curves:
                                    with gr.Row(equal_height=False):
                                        for _cp in _pg_curves:
                                            gr.Image(
                                                value=_cp,
                                                type="filepath",
                                                show_label=False,
                                                interactive=False,
                                                buttons=[],
                                                elem_classes=["full-figure-img"],
                                            )

                    gr.HTML(pipeline_html)

                # --- SECTION B: TRY THE MODEL ---
                with gr.Group(visible=False) as sec_try:
                    gr.Markdown("### &#9654; Try the Model — Live & Real-Time Prediction via FastAPI")
                    with gr.Row():
                        with gr.Column(scale=2, elem_classes=["dark-card"]):
                            try_review = gr.Textbox(
                                value=sample_review, lines=6, label="English Movie Review"
                            )
                            try_realtime_toggle = gr.Checkbox(
                                value=True,
                                label="Real-Time Sentiment (Predict While Typing)",
                            )
                            try_model = gr.Dropdown(
                                choices=init_choices,
                                value=default_model,
                                label="Select Model",
                            )
                            try_model_notice = gr.HTML(value=init_notice_html)
                            with gr.Row():
                                try_pos_preset_btn = gr.Button("Load Positive Sample", size="sm")
                                try_neg_preset_btn = gr.Button("Load Negative Sample", size="sm")
                            try_btn = gr.Button("▶ Analyze Review (with LIME)", elem_classes=["analyze-btn"])
                        with gr.Column(scale=2):
                            try_pred_html = gr.HTML(value=init_pred_html)
                            try_lime_plot = gr.Plot(value=init_lime_fig, show_label=False)
                    try_lime_html = gr.HTML(value=init_detail_html, label="LIME Reference Details")

                # --- SECTION C: MODEL COMPARISON ---
                with gr.Group(visible=False) as sec_comp:
                    with gr.Row():
                        gr.Markdown("### &#128202; Model Comparison (Baseline + 7 Transformers + LoRA)")
                        comp_refresh_btn = gr.Button("Refresh Comparison & Charts", scale=0)
                    comp_table = gr.Dataframe(value=comp_rows, headers=comp_headers, interactive=False)
                    with gr.Row():
                        comp_metric_sel = gr.Radio(
                            choices=["F1-Score", "Accuracy", "Precision", "Recall"],
                            value="F1-Score",
                            label="Performance Metric",
                        )
                        comp_eff_sel = gr.Radio(
                            choices=[
                                "Training Time (seconds)",
                                "Inference Speed (samples/second)",
                                "Inference Time (ms/sample)",
                                "Model Size (MB)",
                                "Total Parameters (M)",
                            ],
                            value="Model Size (MB)",
                            label="Efficiency & Scale Metric",
                        )
                    with gr.Row():
                        comp_plot = gr.Plot(value=init_comp_fig, show_label=False)
                        comp_eff_plot = gr.Plot(
                            value=make_comparison_fig("Model Size (MB)"),
                            show_label=False,
                        )
                    _comp_sum_img = FIGURES_DIR / "model_comparison_summary.png"
                    _multi_roc_img = Path(load_supplemental_manifest().get("multi_model_roc_pr_path") or "")
                    with gr.Row(equal_height=False):
                        if _comp_sum_img.is_file():
                            gr.Image(
                                value=str(_comp_sum_img),
                                type="filepath",
                                show_label=False,
                                interactive=False,
                                buttons=[],
                                elem_classes=["full-figure-img"],
                            )
                        if _multi_roc_img.is_file():
                            gr.Image(
                                value=str(_multi_roc_img),
                                type="filepath",
                                show_label=False,
                                interactive=False,
                                buttons=[],
                                elem_classes=["full-figure-img"],
                            )

                # --- SECTION D: EVALUATION ---
                with gr.Group(visible=False) as sec_eval:
                    gr.Markdown("### &#128200; Dynamic Model Evaluation, Confusion Matrix & Error Analysis")
                    eval_choices = [fn for _, fn, _ in MODEL_ORDER] + ["DistilBERT Full Fine-Tuning (08 Bonus)"]
                    eval_default_choice = (
                        all_res[best_key]["display_name"]
                        if best_key in all_res
                        else (eval_choices[0] if eval_choices else None)
                    )
                    eval_dropdown = gr.Dropdown(
                        choices=eval_choices,
                        value=eval_default_choice,
                        label="Select Model",
                    )
                    eval_init_cm_fig, eval_init_metrics_html = make_cm_fig_and_summary(best_key)
                    eval_init_cm_img, eval_init_lime_img = get_eval_figure_paths(best_key)
                    eval_init_roc_img, eval_init_pr_img, eval_init_train_img, eval_init_prov = get_eval_curve_paths(best_key)
                    with gr.Row():
                        eval_cm_plot = gr.Plot(value=eval_init_cm_fig, show_label=False)
                        eval_metrics_html = gr.HTML(value=eval_init_metrics_html)
                    eval_img_status_html = gr.HTML(
                        value=(
                            f"<div style='font-size:12px;color:#10b981;padding:4px 2px;'>{html_lib.escape(eval_init_prov)}</div>"
                            if eval_init_cm_img
                            else "<div style='font-size:12px;color:#94a3b8;padding:4px 2px;'>Saved Confusion Matrix PNG pending.</div>"
                        )
                    )
                    with gr.Row(equal_height=False):
                        eval_cm_image = gr.Image(
                            value=eval_init_cm_img,
                            type="filepath",
                            show_label=False,
                            interactive=False,
                            visible=bool(eval_init_cm_img),
                            buttons=[],
                            elem_classes=["full-figure-img"],
                            scale=2,
                        )
                        eval_lime_image = gr.Image(
                            value=eval_init_lime_img,
                            type="filepath",
                            show_label=False,
                            interactive=False,
                            visible=bool(eval_init_lime_img),
                            buttons=[],
                            elem_classes=["full-figure-img"],
                            scale=3,
                        )
                    with gr.Row(equal_height=False):
                        eval_roc_image = gr.Image(
                            value=eval_init_roc_img,
                            type="filepath",
                            show_label=False,
                            interactive=False,
                            visible=bool(eval_init_roc_img),
                            buttons=[],
                            elem_classes=["full-figure-img"],
                        )
                        eval_pr_image = gr.Image(
                            value=eval_init_pr_img,
                            type="filepath",
                            show_label=False,
                            interactive=False,
                            visible=bool(eval_init_pr_img),
                            buttons=[],
                            elem_classes=["full-figure-img"],
                        )
                        eval_train_image = gr.Image(
                            value=eval_init_train_img,
                            type="filepath",
                            show_label=False,
                            interactive=False,
                            visible=bool(eval_init_train_img),
                            buttons=[],
                            elem_classes=["full-figure-img"],
                        )
                    gr.Markdown("#### Classification Report (Per-Class & Averages)")
                    eval_cls_report_df = gr.Dataframe(
                        value=build_classification_report_rows(best_key),
                        headers=CLS_REPORT_HEADERS,
                        interactive=False,
                    )
                    gr.Markdown("#### Error Analysis Examples")
                    eval_errors_df = gr.Dataframe(
                        value=[
                            [
                                e["category"],
                                e["true_label"],
                                e["pred_label"],
                                e["confidence"],
                                e["text_snippet"],
                            ]
                            for e in all_res.get(best_key, {}).get("error_examples", [])
                        ],
                        headers=["Category", "Actual", "Predicted", "Confidence", "Review Snippet"],
                        interactive=False,
                    )

                # --- SECTION E: EXPLAINABILITY ---
                with gr.Group(visible=False) as sec_xai:
                    gr.Markdown(
                        "### &#128161; Explainability (LIME) — Live & Test-Set Analysis\n"
                        "Generate a **live LIME explanation** for any review using a verified model, "
                        "or inspect saved offline test-set LIME reference examples below."
                    )
                    with gr.Row():
                        with gr.Column(scale=2, elem_classes=["dark-card"]):
                            xai_live_review = gr.Textbox(
                                value=sample_review,
                                lines=4,
                                label="Review Text for Live LIME Explanation",
                            )
                            xai_live_model = gr.Dropdown(
                                choices=init_choices,
                                value=default_model,
                                label="Select Model for Live LIME",
                            )
                            xai_live_notice = gr.HTML(value=init_notice_html)
                            xai_live_btn = gr.Button("▶ Run Live LIME Explanation", elem_classes=["analyze-btn"])
                        with gr.Column(scale=2):
                            xai_live_detail = gr.HTML(value=init_detail_html)
                            xai_live_plot = gr.Plot(value=init_lime_fig, show_label=False)
                    gr.Markdown("#### Offline Saved Test-Set & Probe LIME Reference Examples")
                    def _load_xai_entry(mkey: str) -> Optional[dict[str, Any]]:
                        res = load_all_results()
                        if mkey in res and res[mkey].get("lime_examples"):
                            return res[mkey]
                        probe = load_probe_result(mkey)
                        if probe and probe.get("lime_examples"):
                            return {
                                "display_name": dict((k, fn) for k, fn, _ in MODEL_ORDER).get(mkey, mkey),
                                "short_name": dict((k, sn) for k, _, sn in MODEL_ORDER).get(mkey, mkey),
                                "lime_examples": probe["lime_examples"],
                                "is_probe": True,
                            }
                        return None

                    xai_choices = [fn for k, fn, _ in MODEL_ORDER if _load_xai_entry(k) is not None]
                    xai_default_choice = (
                        all_res[best_key]["display_name"]
                        if best_key in all_res
                        else (xai_choices[0] if xai_choices else None)
                    )
                    xai_dropdown = gr.Dropdown(
                        choices=xai_choices, value=xai_default_choice, label="Select Model"
                    )
                    xai_case_radio = gr.Radio(
                        choices=[
                            "Correct Positive",
                            "Correct Negative",
                            "Incorrect (False Positive)",
                            "Incorrect (False Negative)",
                        ],
                        value="Correct Positive",
                        label="Prediction Case",
                    )
                    _init_xai_lex = next(
                        (
                            x
                            for x in all_res.get(best_key, {}).get("lime_examples", [])
                            if x["category"] == "Correct Positive"
                        ),
                        None,
                    )
                    _init_xai_info = (
                        f"<div style='background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;padding:10px;font-size:13px;'><strong>{_init_xai_lex['category']}</strong> | True: <strong>{_init_xai_lex['true_label']}</strong> | Pred: <strong>{_init_xai_lex['pred_label']}</strong> ({_init_xai_lex['confidence']:.2%})<br><br><em>{_init_xai_lex['text_snippet']}</em></div>"
                        if _init_xai_lex
                        else "No saved LIME example available yet."
                    )
                    _init_xai_fig = (
                        make_lime_fig(
                            _init_xai_lex["weights"],
                            title=f"LIME ({all_res[best_key]['short_name']}): Correct Positive",
                        )
                        if _init_xai_lex
                        else make_lime_fig([])
                    )
                    _, _init_xai_png = get_eval_figure_paths(best_key)
                    xai_info_html = gr.HTML(value=_init_xai_info)
                    xai_plot = gr.Plot(value=_init_xai_fig, show_label=False)
                    xai_saved_image = gr.Image(
                        value=_init_xai_png,
                        type="filepath",
                        show_label=False,
                        interactive=False,
                        visible=bool(_init_xai_png),
                        buttons=[],
                        elem_classes=["full-figure-img"],
                    )

                # --- SECTION F: LORA VS FULL FINE-TUNING ---
                lora_init_html, lora_init_rows, lora_init_fig = build_lora_comparison_view()
                with gr.Group(visible=False) as sec_lora:
                    gr.Markdown("### &#9889; Bonus: Full Fine-Tuning vs. LoRA (PEFT) on DistilBERT")
                    lora_summary_html = gr.HTML(value=lora_init_html)
                    with gr.Row():
                        with gr.Column(scale=3):
                            lora_comp_df = gr.Dataframe(
                                value=lora_init_rows,
                                headers=["Metric", "Full Fine-Tuning (DistilBERT)", "LoRA PEFT (DistilBERT)"],
                                interactive=False,
                            )
                        with gr.Column(scale=2, elem_classes=["dark-card"]):
                            lora_param_plot = gr.Plot(value=lora_init_fig, show_label=False)
                    _full_ft_cm_p = SUPP_EVAL_DIR / "figures" / "cm_distilbert_full_ft.png"
                    _lora_cm_p = FIGURES_DIR / "cm_distilbert_lora.png"
                    if _full_ft_cm_p.is_file() or _lora_cm_p.is_file():
                        gr.Markdown("#### Test-Set Confusion Matrices (Full Fine-Tuning vs. LoRA PEFT, 24,676 Reviews)")
                        with gr.Row(equal_height=False):
                            if _full_ft_cm_p.is_file():
                                gr.Image(
                                    value=str(_full_ft_cm_p),
                                    type="filepath",
                                    show_label=False,
                                    interactive=False,
                                    buttons=[],
                                    elem_classes=["full-figure-img"],
                                )
                            if _lora_cm_p.is_file():
                                gr.Image(
                                    value=str(_lora_cm_p),
                                    type="filepath",
                                    show_label=False,
                                    interactive=False,
                                    buttons=[],
                                    elem_classes=["full-figure-img"],
                                )
                    _lora_plots_dir = LORA_COMP_DIR / "plots"
                    _lora_plot_files = [
                        _lora_plots_dir / "lora_vs_full_accuracy.png",
                        _lora_plots_dir / "lora_vs_full_f1.png",
                        _lora_plots_dir / "lora_vs_full_training_time.png",
                        _lora_plots_dir / "lora_vs_full_inference_time.png",
                        _lora_plots_dir / "lora_vs_full_model_size.png",
                        _lora_plots_dir / "lora_vs_full_trainable_params.png",
                    ]
                    _existing_lora_plots = [p for p in _lora_plot_files if p.is_file()]
                    if _existing_lora_plots:
                        gr.Markdown("#### Saved Colab T4 Comparison Figures (Full Fine-Tuning vs. LoRA)")
                        for _start in range(0, len(_existing_lora_plots), 3):
                            with gr.Row(equal_height=False):
                                for _lp in _existing_lora_plots[_start : _start + 3]:
                                    gr.Image(
                                        value=str(_lp),
                                        type="filepath",
                                        show_label=False,
                                        interactive=False,
                                        buttons=[],
                                        elem_classes=["full-figure-img"],
                                    )

                # --- SECTION G: ABOUT PROJECT ---
                with gr.Group(visible=False) as sec_about:
                    gr.Markdown(
                        f"""
                    ### &#8505; About Project — English Sentiment Analysis
                    - **Objective**: Classify English movie reviews into **Positive** or **Negative** sentiment using a fair, reproducible experimental pipeline.
                    - **Dataset**: **IMDB 50K Movie Reviews** (`stanfordnlp/imdb`), cleaned of HTML `<br />` tags and deduplicated (`{n_clean_reviews:,}` unique reviews split deterministically into Train / Validation / Test with `SEED=42`).
                    - **Classical Baseline**: TF-IDF (unigrams + bigrams, 50k features) + Logistic Regression tuned on Validation F1.
                    - **Seven Pretrained Hugging Face Models**:
                      1. `distilbert-base-uncased` (DistilBERT)
                      2. `bert-base-uncased` (BERT-base)
                      3. `roberta-base` (RoBERTa-base)
                      4. `albert-base-v2` (ALBERT-base-v2)
                      5. `google/electra-small-discriminator` (ELECTRA-small)
                      6. `microsoft/deberta-v3-small` (DeBERTa-v3-small)
                      7. `microsoft/MiniLM-L12-H384-uncased` (MiniLM-L12)
                      8. `distilbert-base-uncased + LoRA` (DistilBERT LoRA PEFT Adapter)
                    - **Bonus Features**: FastAPI backend (`{html_lib.escape(client.base_url)}`), Gradio dashboard, Real-Time NLP live prediction while typing, and LoRA (PEFT) vs Full Fine-Tuning comparison (`notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb`).
                    """
                    )
                    _eda_files = [
                        p
                        for p in (
                            FIGURES_DIR / "eda_class_distribution.png",
                            FIGURES_DIR / "eda_review_lengths.png",
                        )
                        if p.is_file()
                    ]
                    if _eda_files:
                        gr.Markdown("#### Dataset Exploratory Data Analysis (IMDB 50K Clean Split)")
                        with gr.Row(equal_height=False):
                            for _ep in _eda_files:
                                gr.Image(
                                    value=str(_ep),
                                    type="filepath",
                                    show_label=False,
                                    interactive=False,
                                    buttons=[],
                                    elem_classes=["full-figure-img"],
                                )

        realtime_lock = threading.Lock()
        realtime_state = {"seq": 0}

        def run_realtime_prediction(
            review_text: str,
            model_key: Optional[str],
            realtime_enabled: bool,
        ):
            if not realtime_enabled:
                return gr.update()
            with realtime_lock:
                realtime_state["seq"] += 1
                my_seq = realtime_state["seq"]

            cleaned = clean_review_text(str(review_text or ""))
            if not cleaned:
                return (
                    "<div style='background:#0d1526;border:1px solid #1e3a5f;border-radius:14px;padding:16px;color:#94a3b8;font-size:13px;'>"
                    "Start typing an English movie review above to see real-time sentiment updates."
                    "</div>"
                )
            time.sleep(0.25)
            with realtime_lock:
                if realtime_state["seq"] != my_seq:
                    return gr.update()

            if not model_key:
                return format_error_card_html("Select a model to run real-time sentiment analysis.")

            api_res = client.predict(cleaned, model_key)
            with realtime_lock:
                if realtime_state["seq"] != my_seq:
                    return gr.update()
            if not api_res.ok or not api_res.data:
                return format_error_card_html(api_res.error or "Real-time prediction unavailable for selected model.")
            return format_prediction_card_html(api_res.data, live_mode=True)

        def switch_section(tab_name: str):
            return [
                gr.update(visible=(tab_name == "Home")),
                gr.update(visible=(tab_name == "Try the Model")),
                gr.update(visible=(tab_name == "Model Comparison")),
                gr.update(visible=(tab_name == "Evaluation")),
                gr.update(visible=(tab_name == "Explainability")),
                gr.update(visible=(tab_name == "LoRA vs Full FT")),
                gr.update(visible=(tab_name == "About Project")),
            ]

        def refresh_models_from_api(
            current_home_model: Optional[str],
            current_try_model: Optional[str],
            current_xai_model: Optional[str],
            home_metric: str,
            comp_metric: str,
            eff_metric: str,
        ):
            choices, dflt, new_meta, err = fetch_model_catalog(client, include_unavailable=True)
            meta_state_cache.clear()
            meta_state_cache.update(new_meta)

            home_val = current_home_model if current_home_model in new_meta else dflt
            try_val = current_try_model if current_try_model in new_meta else dflt
            xai_val = current_xai_model if current_xai_model in new_meta else dflt

            home_notice = format_model_notice_html(home_val, meta_state_cache, api_error=err, api_url=client.base_url)
            try_notice = format_model_notice_html(try_val, meta_state_cache, api_error=err, api_url=client.base_url)
            xai_notice = format_model_notice_html(xai_val, meta_state_cache, api_error=err, api_url=client.base_url)
            status_html = build_dashboard_status_html(
                client, meta_state_cache, api_error=err, n_clean_reviews=n_clean_reviews
            )
            cm_fig, cm_html = make_cm_fig_and_summary(home_val)
            l_html, l_rows, l_fig = build_lora_comparison_view()
            comp_rows_ref = get_comparison_table_rows()
            h_comp_fig = make_comparison_fig(home_metric)
            c_perf_fig = make_comparison_fig(comp_metric)
            c_eff_fig = make_comparison_fig(eff_metric)
            return (
                gr.update(choices=choices, value=home_val),
                gr.update(choices=choices, value=try_val),
                gr.update(choices=choices, value=xai_val),
                home_notice,
                try_notice,
                xai_notice,
                status_html,
                cm_fig,
                cm_html,
                h_comp_fig,
                comp_rows_ref,
                c_perf_fig,
                c_eff_fig,
                l_html,
                l_rows,
                l_fig,
            )

        def on_model_selected(selected_key: Optional[str]) -> tuple[str, Any, str]:
            if selected_key and selected_key not in meta_state_cache:
                _, _, new_meta, err = fetch_model_catalog(client, include_unavailable=True)
                if not err:
                    meta_state_cache.clear()
                    meta_state_cache.update(new_meta)
                else:
                    return (
                        format_model_notice_html(selected_key, meta_state_cache, api_error=err, api_url=client.base_url),
                        make_saved_lime_for_model(selected_key),
                        _saved_lime_detail_for_model(selected_key),
                    )
            return (
                format_model_notice_html(selected_key, meta_state_cache, api_url=client.base_url),
                make_saved_lime_for_model(selected_key),
                _saved_lime_detail_for_model(selected_key),
            )

        def refresh_comparison_tab(perf_metric: str, eff_metric: str):
            generate_comparison_artifacts(docs_dir=DOCS_DIR, models_dir=MODELS_DIR)
            rows = get_comparison_table_rows()
            fig_perf = make_comparison_fig(perf_metric)
            fig_eff = make_comparison_fig(eff_metric)
            refreshed_res = load_all_results()
            eval_all_choices = [fn for _, fn, _ in MODEL_ORDER] + ["DistilBERT Full Fine-Tuning (08 Bonus)"]
            xai_refreshed_choices = [fn for k, fn, _ in MODEL_ORDER if _load_xai_entry(k) is not None]
            if refreshed_res:
                fair_pool = [k for k, v in refreshed_res.items() if not v.get("cpu_fallback_active")] or list(refreshed_res.keys())
                r_best = max(fair_pool, key=lambda k: refreshed_res[k]["test_metrics"]["f1"])
                best_eval_choice = refreshed_res[r_best]["display_name"]
            else:
                best_eval_choice = eval_all_choices[0] if eval_all_choices else None
            best_xai_choice = best_eval_choice if best_eval_choice in xai_refreshed_choices else (xai_refreshed_choices[0] if xai_refreshed_choices else None)
            status_html = build_dashboard_status_html(
                client, meta_state_cache, n_clean_reviews=n_clean_reviews
            )
            return (
                rows,
                fig_perf,
                fig_eff,
                status_html,
                gr.update(choices=eval_all_choices, value=best_eval_choice),
                gr.update(choices=xai_refreshed_choices, value=best_xai_choice),
            )

        def run_live_xai(review_text: str, model_key: Optional[str]):
            if not model_key:
                return format_error_card_html("No model selected."), make_lime_fig([], empty_message="Select a model.")
            if not str(review_text or "").strip():
                return format_error_card_html("Please enter a non-empty review."), make_lime_fig([], empty_message="Empty text.")
            exp_res = client.explain(review_text, model_key, num_features=8)
            if not exp_res.ok or not exp_res.data:
                return (
                    format_error_card_html(exp_res.error or "Live LIME explanation unavailable for this model."),
                    make_lime_fig([], empty_message="Live LIME unavailable for selected model."),
                )
            d = exp_res.data
            short_label = dict((k, s) for k, _, s in MODEL_ORDER).get(model_key, model_key)
            weights = d.get("weights", [])
            fig = make_lime_fig(weights, title=f"Live LIME ({short_label}): {d.get('sentiment', '')}")
            top_words = ", ".join(
                f"{html_lib.escape(str(w['word']))} ({float(w['weight']):+.4f})"
                for w in weights[:6]
            )
            detail = (
                "<div style='background:#0a1120;border:1px solid #10b981;border-radius:10px;padding:12px;font-size:13px;color:#cbd5e1;'>"
                f"<strong>{html_lib.escape(str(d.get('model_name', model_key)))}</strong> predicts "
                f"<strong>{html_lib.escape(str(d.get('sentiment')))}</strong> ({float(d.get('confidence', 0.0)):.2%}) "
                f"in <strong>{float(d.get('explain_ms', 0.0)):.0f} ms</strong> ({int(d.get('num_samples', 0))} samples).<br>"
                f"Top contributors: <code>{top_words}</code></div>"
            )
            return detail, fig

        nav.change(
            switch_section,
            inputs=[nav],
            outputs=[sec_home, sec_try, sec_comp, sec_eval, sec_xai, sec_lora, sec_about],
        )

        refresh_btn.click(
            refresh_models_from_api,
            inputs=[home_model, try_model, xai_live_model, home_metric_radio, comp_metric_sel, comp_eff_sel],
            outputs=[
                home_model,
                try_model,
                xai_live_model,
                home_model_notice,
                try_model_notice,
                xai_live_notice,
                sidebar_status_html,
                home_cm_plot,
                home_cm_metrics,
                home_comp_plot,
                comp_table,
                comp_plot,
                comp_eff_plot,
                lora_summary_html,
                lora_comp_df,
                lora_param_plot,
            ],
        )

        def on_home_model_changed(selected_key: Optional[str], review_text: str):
            notice, lime_fig, _ = on_model_selected(selected_key)
            cm_fig, cm_html = make_cm_fig_and_summary(selected_key)
            if selected_key and str(review_text or "").strip():
                pred_html, _, _ = run_api_prediction(
                    review_text, selected_key, client, compute_live_lime=False
                )
            else:
                pred_html = format_error_card_html("Enter a movie review and select an available model.")
            return notice, pred_html, lime_fig, cm_fig, cm_html

        def on_try_model_changed(selected_key: Optional[str], review_text: str, _realtime_enabled: bool):
            notice, lime_fig, lime_detail = on_model_selected(selected_key)
            if selected_key and str(review_text or "").strip():
                pred_html, _, _ = run_api_prediction(
                    review_text, selected_key, client, compute_live_lime=False
                )
            else:
                pred_html = (
                    "<div style='background:#0d1526;border:1px solid #1e3a5f;border-radius:14px;padding:16px;color:#94a3b8;font-size:13px;'>"
                    "Enter an English movie review above to classify its sentiment."
                    "</div>"
                )
            return notice, pred_html, lime_fig, lime_detail

        def apply_home_sample(txt: str, mdl_key: Optional[str]):
            pred_html, lime_fig, _ = run_api_prediction(txt, mdl_key, client, compute_live_lime=False)
            return txt, pred_html, lime_fig

        def apply_try_sample(txt: str, mdl_key: Optional[str]):
            pred_html, lime_fig, lime_detail = run_api_prediction(txt, mdl_key, client, compute_live_lime=False)
            return txt, pred_html, lime_fig, lime_detail

        home_model.change(
            on_home_model_changed,
            inputs=[home_model, home_review],
            outputs=[home_model_notice, home_pred_html, home_lime_plot, home_cm_plot, home_cm_metrics],
        )
        home_pos_preset_btn.click(
            lambda mdl: apply_home_sample(sample_review, mdl),
            inputs=[home_model],
            outputs=[home_review, home_pred_html, home_lime_plot],
        )
        home_neg_preset_btn.click(
            lambda mdl: apply_home_sample(neg_sample_review, mdl),
            inputs=[home_model],
            outputs=[home_review, home_pred_html, home_lime_plot],
        )
        try_model.change(
            on_try_model_changed,
            inputs=[try_model, try_review, try_realtime_toggle],
            outputs=[try_model_notice, try_pred_html, try_lime_plot, try_lime_html],
        )
        try_pos_preset_btn.click(
            lambda mdl: apply_try_sample(sample_review, mdl),
            inputs=[try_model],
            outputs=[try_review, try_pred_html, try_lime_plot, try_lime_html],
        )
        try_neg_preset_btn.click(
            lambda mdl: apply_try_sample(neg_sample_review, mdl),
            inputs=[try_model],
            outputs=[try_review, try_pred_html, try_lime_plot, try_lime_html],
        )
        try_review.input(
            run_realtime_prediction,
            inputs=[try_review, try_model, try_realtime_toggle],
            outputs=[try_pred_html],
            trigger_mode="always_last",
        )
        xai_live_model.change(
            on_model_selected,
            inputs=[xai_live_model],
            outputs=[xai_live_notice, xai_live_plot, xai_live_detail],
        )

        home_btn.click(
            lambda txt, mdl: run_api_prediction(txt, mdl, client)[:2],
            inputs=[home_review, home_model],
            outputs=[home_pred_html, home_lime_plot],
        )
        home_metric_radio.change(
            make_comparison_fig, inputs=[home_metric_radio], outputs=[home_comp_plot]
        )
        comp_metric_sel.change(
            make_comparison_fig, inputs=[comp_metric_sel], outputs=[comp_plot]
        )
        comp_eff_sel.change(
            make_comparison_fig, inputs=[comp_eff_sel], outputs=[comp_eff_plot]
        )
        comp_refresh_btn.click(
            refresh_comparison_tab,
            inputs=[comp_metric_sel, comp_eff_sel],
            outputs=[comp_table, comp_plot, comp_eff_plot, sidebar_status_html, eval_dropdown, xai_dropdown],
        )

        try_btn.click(
            lambda txt, mdl: run_api_prediction(txt, mdl, client),
            inputs=[try_review, try_model],
            outputs=[try_pred_html, try_lime_plot, try_lime_html],
        )
        xai_live_btn.click(
            run_live_xai,
            inputs=[xai_live_review, xai_live_model],
            outputs=[xai_live_detail, xai_live_plot],
        )

        def update_eval_view(display_name: Optional[str]):
            res = load_all_results()
            if display_name == "DistilBERT Full Fine-Tuning (08 Bonus)":
                mkey = "distilbert_full_ft"
            else:
                mkey = next((k for k, fn, _ in MODEL_ORDER if fn == display_name), None)
            if not mkey:
                mkey = next((k for k, v in res.items() if v.get("display_name") == display_name), None)
            fig, mhtml = make_cm_fig_and_summary(mkey)
            cm_img, lime_img = get_eval_figure_paths(mkey)
            roc_img, pr_img, train_img, prov_note = get_eval_curve_paths(mkey)
            short_nm = (
                "DistilBERT Full FT (08 Bonus)"
                if mkey == "distilbert_full_ft"
                else dict((k, s) for k, _, s in MODEL_ORDER).get(mkey or "", display_name or "Selected Model")
            )
            if mkey == "deberta":
                img_status = (
                    "<div style='font-size:12px;color:#fbbf24;padding:4px 2px;'>"
                    f"<strong>Illustrative Visual Templates:</strong> {html_lib.escape(prov_note)}"
                    "</div>"
                )
            elif cm_img:
                img_status = (
                    "<div style='font-size:12px;color:#10b981;padding:4px 2px;'>"
                    f"<strong>{html_lib.escape(short_nm)}</strong> — {html_lib.escape(prov_note)}"
                    "</div>"
                )
            else:
                img_status = (
                    "<div style='font-size:12px;color:#94a3b8;padding:4px 2px;'>"
                    f"Saved visual pending for <strong>{html_lib.escape(short_nm)}</strong>."
                    "</div>"
                )
            cls_rows = build_classification_report_rows(mkey)
            if not cls_rows:
                cls_rows = [["Weights Awaiting Download", "Illustrative Template", "Illustrative Template", "Illustrative Template", "Illustrative Template"]]
            errs = [
                [e["category"], e["true_label"], e["pred_label"], e["confidence"], e["text_snippet"]]
                for e in res.get(mkey, {}).get("error_examples", [])
            ]
            if not errs:
                probe_d = load_probe_result(mkey)
                if probe_d and probe_d.get("lime_examples"):
                    errs = [
                        [e["category"], e["true_label"], e["pred_label"], round(float(e["confidence"]), 4), e["text_snippet"]]
                        for e in probe_d["lime_examples"]
                    ]
                elif mkey == "distilbert_full_ft":
                    ft_p = load_probe_result("distilbert_full_ft") or {}
                    ft_acc = ft_p.get("accuracy")
                    ft_acc_lbl = f"Acc {float(ft_acc):.4f}" if ft_acc is not None else "Verified"
                    errs = [["Colab Summary", "Positive/Negative", "Logged in NB 08", ft_acc_lbl, "Confusion matrix & aggregate test metrics logged from 24,676-review Colab T4 run (see NB 08)."]]
                else:
                    errs = [["Awaiting Weights", "Positive/Negative", "Template Shown", "Illustrative", f"Illustrative visual templates active for {short_nm} until Colab T4 weights are downloaded."]]
            return (
                fig,
                mhtml,
                img_status,
                gr.update(value=cm_img, visible=bool(cm_img)),
                gr.update(value=lime_img, visible=bool(lime_img)),
                gr.update(value=roc_img, visible=bool(roc_img)),
                gr.update(value=pr_img, visible=bool(pr_img)),
                gr.update(value=train_img, visible=bool(train_img)),
                cls_rows,
                errs,
            )

        eval_dropdown.change(
            update_eval_view,
            inputs=[eval_dropdown],
            outputs=[
                eval_cm_plot,
                eval_metrics_html,
                eval_img_status_html,
                eval_cm_image,
                eval_lime_image,
                eval_roc_image,
                eval_pr_image,
                eval_train_image,
                eval_cls_report_df,
                eval_errors_df,
            ],
        )

        def update_xai_view(display_name: Optional[str], case_cat: str):
            res = load_all_results()
            mkey = next((k for k, fn, _ in MODEL_ORDER if fn == display_name), None)
            if not mkey:
                mkey = next((k for k, v in res.items() if v.get("display_name") == display_name), None)
            entry = _load_xai_entry(mkey) if mkey else None
            if not entry:
                return (
                    "No model data available.",
                    make_lime_fig([]),
                    gr.update(value=None, visible=False),
                )
            lex = next(
                (x for x in entry.get("lime_examples", []) if x["category"] == case_cat),
                None,
            )
            _, lime_png = get_eval_figure_paths(mkey)
            if not lex:
                return (
                    f"No saved LIME example for {case_cat} on {entry['short_name']}.",
                    make_lime_fig([]),
                    gr.update(value=lime_png, visible=bool(lime_png)),
                )
            scope_tag = " [250-Review Probe]" if entry.get("is_probe") else ""
            info = (
                f"<div style='background:#0a1120;border:1px solid #1e3a5f;border-radius:10px;padding:10px;font-size:13px;'>"
                f"<strong>{case_cat}{scope_tag}</strong> | True: <strong>{lex['true_label']}</strong> | "
                f"Pred: <strong>{lex['pred_label']}</strong> ({lex['confidence']:.2%})<br><br><em>{lex['text_snippet']}</em></div>"
            )
            return (
                info,
                make_lime_fig(lex["weights"], title=f"LIME ({entry['short_name']}): {case_cat}"),
                gr.update(value=lime_png, visible=bool(lime_png)),
            )

        xai_dropdown.change(
            update_xai_view, inputs=[xai_dropdown, xai_case_radio], outputs=[xai_info_html, xai_plot, xai_saved_image]
        )
        xai_case_radio.change(
            update_xai_view, inputs=[xai_dropdown, xai_case_radio], outputs=[xai_info_html, xai_plot, xai_saved_image]
        )

    return demo


def launch_gui(
    host: str = "127.0.0.1",
    port: int = 7860,
    api_url: Optional[str] = None,
    prevent_thread_lock: bool = False,
):
    client = SentimentAPIClient(base_url=get_api_base_url(api_url))
    demo = build_gradio_app(client)
    launch_kwargs: dict[str, Any] = {
        "server_name": host,
        "server_port": port,
        "share": False,
        "debug": False,
        "prevent_thread_lock": prevent_thread_lock,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Base(primary_hue="teal", neutral_hue="slate")
    if "head" in launch_params:
        launch_kwargs["head"] = (
            "<script>document.documentElement.classList.add('dark');"
            "try{localStorage.setItem('theme','dark');}catch(e){}</script>"
        )
    if "allowed_paths" in launch_params:
        launch_kwargs["allowed_paths"] = [
            str(PROJECT_ROOT),
            str(DOCS_DIR),
            str(FIGURES_DIR),
            str(LORA_COMP_DIR),
            str(ARTIFACTS_DIR),
            str(SUPP_EVAL_DIR),
            str(ILLUST_VIS_DIR),
        ]
    return demo.launch(**launch_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the English Sentiment Analysis Gradio GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Gradio bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port (default: 7860)")
    parser.add_argument(
        "--api-url",
        default=None,
        help="FastAPI backend base URL (defaults to SENTIMENT_API_URL or http://127.0.0.1:8000)",
    )
    args = parser.parse_args()
    launch_gui(host=args.host, port=args.port, api_url=args.api_url, prevent_thread_lock=False)


if __name__ == "__main__":
    main()
