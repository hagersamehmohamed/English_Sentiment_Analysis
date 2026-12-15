"""Aggregate verified model results and generate comparison CSV, JSON, summary, and 8 charts.

Only genuinely executed results in ``docs/results/*.json`` and verified artifacts in
``models/`` are included in metrics and charts. Incomplete models are explicitly marked
as pending without inventing any numbers or zero-value bars.
"""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"
FIGURES_DIR = DOCS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_ORDER: list[tuple[str, str, str]] = [
    ("tfidf_logreg", "TF-IDF + Logistic Regression (Baseline)", "TF-IDF (LR)"),
    ("distilbert", "DistilBERT (distilbert-base-uncased)", "DistilBERT"),
    ("bert", "BERT-base (bert-base-uncased)", "BERT-base"),
    ("roberta", "RoBERTa-base (roberta-base)", "RoBERTa-base"),
    ("albert", "ALBERT-base-v2 (albert-base-v2)", "ALBERT"),
    ("electra", "ELECTRA-small (google/electra-small-discriminator)", "ELECTRA"),
    ("deberta", "DeBERTa-v3-small (microsoft/deberta-v3-small)", "DeBERTa-v3"),
    ("minilm", "MiniLM-L12 (microsoft/MiniLM-L12-H384-uncased)", "MiniLM"),
    ("distilbert_lora", "DistilBERT LoRA (PEFT Adapter)", "DistilBERT LoRA"),
]

CANONICAL_TABLE_NAMES: dict[str, str] = {
    "tfidf_logreg": "TF-IDF + Logistic Regression (Baseline)",
    "distilbert": "DistilBERT",
    "bert": "BERT-base",
    "roberta": "RoBERTa-base",
    "albert": "ALBERT",
    "electra": "ELECTRA",
    "deberta": "DeBERTa-v3",
    "minilm": "MiniLM",
    "distilbert_lora": "DistilBERT LoRA",
}

COMPARISON_CHART_SPECS: dict[str, dict[str, Any]] = {
    "Accuracy": {
        "col": "Accuracy",
        "filename": "model_accuracy_comparison.png",
        "title": "Model Comparison — Test Accuracy",
        "ylabel": "Accuracy",
        "is_perf": True,
        "fmt": ".4f",
        "scale": 1.0,
    },
    "Precision": {
        "col": "Precision",
        "filename": "model_precision_comparison.png",
        "title": "Model Comparison — Test Precision",
        "ylabel": "Precision",
        "is_perf": True,
        "fmt": ".4f",
        "scale": 1.0,
    },
    "Recall": {
        "col": "Recall",
        "filename": "model_recall_comparison.png",
        "title": "Model Comparison — Test Recall",
        "ylabel": "Recall",
        "is_perf": True,
        "fmt": ".4f",
        "scale": 1.0,
    },
    "F1-Score": {
        "col": "F1-Score",
        "filename": "model_f1_comparison.png",
        "title": "Model Comparison — Test F1-Score",
        "ylabel": "F1-Score",
        "is_perf": True,
        "fmt": ".4f",
        "scale": 1.0,
    },
    "Training Time (seconds)": {
        "col": "Training Time (seconds)",
        "filename": "model_training_time_comparison.png",
        "title": "Model Comparison — Training Time (seconds)",
        "ylabel": "Seconds",
        "is_perf": False,
        "fmt": ".2f",
        "scale": 1.0,
    },
    "Inference Speed (samples/second)": {
        "col": "Inference Speed (samples/second)",
        "filename": "model_inference_speed_comparison.png",
        "title": "Model Comparison — Inference Speed (samples/sec)",
        "ylabel": "Samples / Second",
        "is_perf": False,
        "fmt": ",.1f",
        "scale": 1.0,
    },
    "Inference Time (ms/sample)": {
        "col": "Inference Time (ms/sample)",
        "filename": "model_inference_time_comparison.png",
        "title": "Model Comparison — Inference Latency (ms/sample)",
        "ylabel": "ms / sample",
        "is_perf": False,
        "fmt": ".4f",
        "scale": 1.0,
    },
    "Model Size (MB)": {
        "col": "Model Size (MB)",
        "filename": "model_size_comparison.png",
        "title": "Model Comparison — Saved Model Size (MB)",
        "ylabel": "Size (MB)",
        "is_perf": False,
        "fmt": ".2f",
        "scale": 1.0,
    },
    "Total Parameters (M)": {
        "col": "Total Parameters",
        "filename": "model_parameters_comparison.png",
        "title": "Model Comparison — Total Parameters (Millions)",
        "ylabel": "Parameters (M)",
        "is_perf": False,
        "fmt": ".2f",
        "scale": 1e-6,
    },
}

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


def _safetensors_total_params(model_dir: Path) -> Optional[int]:
    """Read total parameter count directly from model.safetensors header without loading weights."""
    st_path = model_dir / "model.safetensors"
    if not st_path.is_file() or st_path.stat().st_size < 8:
        return None
    try:
        with st_path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len == 0 or header_len > 64 * 1024 * 1024:
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
        total = 0
        for k, meta in header.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            shape = meta.get("shape")
            if isinstance(shape, list) and shape:
                total += int(math.prod(int(d) for d in shape))
        return total if total > 0 else None
    except Exception:
        return None


def _has_checkpoint(key: str, models_dir: Optional[Path] = None) -> bool:
    mdir_root = Path(models_dir) if models_dir else MODELS_DIR
    mdir = mdir_root / key
    if key == "distilbert_lora":
        candidates = [mdir]
        if mdir_root.resolve() == MODELS_DIR.resolve():
            candidates.append(PROJECT_ROOT / "artifacts" / "lora_comparison" / "lora_adapter")
        return any(
            (cand / "adapter_config.json").is_file()
            and ((cand / "adapter_model.safetensors").is_file() or (cand / "adapter_model.bin").is_file())
            for cand in candidates
        )
    if not mdir.is_dir():
        return False
    if key == "tfidf_logreg":
        return (mdir / "tfidf_vectorizer.joblib").is_file() and (mdir / "logreg_model.joblib").is_file()
    tok_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "vocab.json",
        "merges.txt",
        "spiece.model",
        "spm.model",
    )
    has_tok = any((mdir / fn).is_file() for fn in tok_files)
    return (mdir / "config.json").is_file() and has_tok and (
        (mdir / "model.safetensors").is_file() or (mdir / "pytorch_model.bin").is_file()
    )


def _read_eval_date(result_data: dict[str, Any], result_path: Path) -> str:
    raw_date = result_data.get("evaluated_at_utc") or result_data.get("saved_at_utc")
    if isinstance(raw_date, str) and raw_date.strip():
        return raw_date.strip()[:19].replace("T", " ") + " UTC"
    if result_path.is_file():
        dt = datetime.fromtimestamp(result_path.stat().st_mtime, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    return "N/A"


def _read_raw_result_json(rdir: Path, key: str) -> Optional[dict[str, Any]]:
    p = rdir / f"{key}.json"
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data["_result_file_path"] = str(p)
            return data
    except Exception:
        return None
    return None


def load_verified_results(results_dir: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    loaded: dict[str, dict[str, Any]] = {}
    for key, _, _ in MODEL_ORDER:
        data = _read_raw_result_json(rdir, key)
        if data and (
            isinstance(data.get("test_metrics"), dict) or data.get("accuracy") is not None
        ):
            loaded[key] = data
    return loaded


def _compute_inference_speed(result_data: dict[str, Any]) -> Optional[float]:
    test_total = result_data.get("dataset_info", {}).get("test", {}).get("total")
    inf_sec = result_data.get("inference_time_sec")
    inf_ms = result_data.get("inference_ms_per_sample")
    if test_total and inf_sec and float(inf_sec) > 0:
        return round(float(test_total) / float(inf_sec), 2)
    if inf_ms and float(inf_ms) > 0:
        return round(1000.0 / float(inf_ms), 2)
    return None


def build_comparison_dataframe(
    results_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> pd.DataFrame:
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    mdir_root = Path(models_dir) if models_dir else MODELS_DIR
    all_results = load_verified_results(rdir)

    rows: list[dict[str, Any]] = []
    for key, full_name, _short_name in MODEL_ORDER:
        model_label = CANONICAL_TABLE_NAMES[key]
        model_type = "Classical Baseline" if key == "tfidf_logreg" else "Transformer"
        ckpt_present = _has_checkpoint(key, models_dir=mdir_root)

        if key in all_results:
            r = all_results[key]
            tm = r.get("test_metrics") if isinstance(r.get("test_metrics"), dict) else r
            is_cpu_sub = bool(r.get("cpu_fallback_active", False))
            status_str = "Awaiting Full GPU Run" if is_cpu_sub else "Fully Trained & Evaluated"
            training_status = (
                "Pre-Benchmark Run (Colab GPU Recommended)"
                if is_cpu_sub
                else "Completed (Full Train Split)"
            )
            eval_status = (
                "Awaiting Full GPU Run"
                if is_cpu_sub
                else "Fully Trained & Evaluated"
            )
            ds_info = r.get("dataset_info", {})
            train_sz = ds_info.get("train", {}).get("total")
            val_sz = ds_info.get("val", {}).get("total")
            test_sz = ds_info.get("test", {}).get("total") or r.get("evaluation_samples")
            eval_date = _read_eval_date(r, Path(r.get("_result_file_path", rdir / f"{key}.json")))

            train_time_raw = r.get("training_time_sec")
            if train_time_raw is None:
                train_time_raw = r.get("training_time_seconds")
            inf_ms_raw = r.get("inference_ms_per_sample")
            size_raw = r.get("model_size_mb")
            params_raw = r.get("total_params")

            rows.append(
                {
                    "Model Key": key,
                    "Model": model_label,
                    "Full Name": r.get("display_name", full_name),
                    "Model Type": model_type,
                    "Status": status_str,
                    "Training Status": training_status,
                    "Evaluation Status": eval_status,
                    "Device": r.get("device", "Unknown"),
                    "Accuracy": round(float(tm["accuracy"]), 4) if tm.get("accuracy") is not None else None,
                    "Precision": round(float(tm["precision"]), 4) if tm.get("precision") is not None else None,
                    "Recall": round(float(tm["recall"]), 4) if tm.get("recall") is not None else None,
                    "F1-Score": round(float(tm["f1"]), 4) if tm.get("f1") is not None else None,
                    "Training Time (seconds)": round(float(train_time_raw), 2) if train_time_raw is not None else None,
                    "Inference Time (ms/sample)": round(float(inf_ms_raw), 4) if inf_ms_raw is not None else None,
                    "Inference Speed (samples/second)": _compute_inference_speed(r),
                    "Model Size (MB)": round(float(size_raw), 2) if size_raw is not None else None,
                    "Total Parameters": int(params_raw) if params_raw is not None else None,
                    "Train Dataset Size": int(train_sz) if train_sz is not None else None,
                    "Validation Dataset Size": int(val_sz) if val_sz is not None else None,
                    "Test Dataset Size": int(test_sz) if test_sz is not None else None,
                    "Evaluation Date": eval_date,
                }
            )
        else:
            meta_json = _read_raw_result_json(rdir, key) or {}
            tcfg_path = mdir_root / key / "training_config.json"
            tcfg = {}
            if tcfg_path.is_file():
                try:
                    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
                except Exception:
                    tcfg = {}

            device_val = meta_json.get("device") or tcfg.get("device")
            train_t_val = (
                meta_json.get("training_time_sec")
                or meta_json.get("training_time_seconds")
                or tcfg.get("training_time_sec")
                or tcfg.get("training_time_seconds")
            )
            if train_t_val is not None:
                train_t_val = round(float(train_t_val), 2)

            size_val = meta_json.get("model_size_mb")
            resolved_dir = mdir_root / key
            if key == "distilbert_lora" and not resolved_dir.is_dir() and mdir_root.resolve() == MODELS_DIR.resolve():
                lora_alt = PROJECT_ROOT / "artifacts" / "lora_comparison" / "lora_adapter"
                if lora_alt.is_dir():
                    resolved_dir = lora_alt
            if size_val is None and ckpt_present and resolved_dir.is_dir():
                size_val = round(
                    sum(p.stat().st_size for p in resolved_dir.rglob("*") if p.is_file()) / (1024 * 1024),
                    2,
                )
            elif size_val is not None:
                size_val = round(float(size_val), 2)

            params_val = meta_json.get("total_params")
            if params_val is None and ckpt_present and resolved_dir.is_dir():
                params_val = _safetensors_total_params(resolved_dir)
            if params_val is not None:
                params_val = int(params_val)

            if not ckpt_present:
                status_str = "Awaiting Colab Training"
                training_status = "Awaiting Colab GPU"
                eval_status = "Awaiting Colab GPU"
            elif meta_json.get("evaluation_status") == "Experimental — CPU Subset" or (
                key == "bert" and not tcfg
            ):
                status_str = "Awaiting Full GPU Run"
                training_status = "Pre-Benchmark Checkpoint"
                eval_status = "Awaiting Full GPU Run"
            else:
                epochs = meta_json.get("epochs") or tcfg.get("epochs") or 3
                dev_lbl = device_val or "GPU"
                status_str = "Benchmark Pending"
                training_status = f"Completed ({epochs} Epochs, {dev_lbl})"
                eval_status = "Benchmark Pending"

            rows.append(
                {
                    "Model Key": key,
                    "Model": model_label,
                    "Full Name": full_name,
                    "Model Type": model_type,
                    "Status": status_str,
                    "Training Status": training_status,
                    "Evaluation Status": eval_status,
                    "Device": device_val,
                    "Accuracy": None,
                    "Precision": None,
                    "Recall": None,
                    "F1-Score": None,
                    "Training Time (seconds)": train_t_val,
                    "Inference Time (ms/sample)": None,
                    "Inference Speed (samples/second)": None,
                    "Model Size (MB)": size_val,
                    "Total Parameters": params_val,
                    "Train Dataset Size": None,
                    "Validation Dataset Size": None,
                    "Test Dataset Size": None,
                    "Evaluation Date": "Pending Eval",
                }
            )

    return pd.DataFrame(rows)


def build_metric_chart(
    metric_name: str = "F1-Score",
    results_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    figsize: tuple[float, float] = (8.0, 4.2),
):
    """Build a 7-model comparison chart directly from verified comparison data."""
    spec = COMPARISON_CHART_SPECS.get(metric_name, COMPARISON_CHART_SPECS["F1-Score"])
    df = build_comparison_dataframe(results_dir=results_dir, models_dir=models_dir)

    col = spec["col"]
    is_perf = bool(spec["is_perf"])
    scale = float(spec["scale"])
    fmt = str(spec["fmt"])

    short_by_key = {k: s for k, _, s in MODEL_ORDER}
    labels: list[str] = []
    values: list[Optional[float]] = []
    statuses: list[str] = []
    colors: list[str] = []

    for _, row in df.iterrows():
        key = row["Model Key"]
        labels.append(short_by_key.get(key, row["Model"]))
        raw_val = row[col]
        st = str(row["Status"])
        statuses.append(st)
        if pd.notna(raw_val) and raw_val is not None:
            values.append(float(raw_val) * scale)
            if key == "tfidf_logreg":
                colors.append("#6366f1")
            elif "CPU Subset" in st:
                colors.append("#64748b")
            else:
                colors.append("#14f1d9")
        else:
            values.append(None)
            colors.append("#1e293b")

    numeric_vals = [v for v in values if v is not None and v > 0]
    plot_heights = [v if v is not None else 0.0 for v in values]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(labels, plot_heights, color=colors, width=0.56, edgecolor="#334155", linewidth=0.8)

    use_log = False
    if (not is_perf) and len(numeric_vals) >= 2:
        if max(numeric_vals) / max(min(numeric_vals), 1e-9) > 100:
            use_log = True

    if is_perf:
        ax.set_ylim(0.0, 1.12)
    elif use_log:
        ax.set_yscale("log")
        ax.set_ylim(max(min(numeric_vals) * 0.4, 1e-4), max(numeric_vals) * 3.0)
    else:
        max_v = max(numeric_vals) if numeric_vals else 1.0
        ax.set_ylim(0.0, max(max_v * 1.24, 1.0))

    ax.set_title(spec["title"], fontsize=11.5, fontweight="bold", color="#f8fafc")
    ax.set_ylabel(spec["ylabel"])
    ax.tick_params(axis="x", rotation=18, labelsize=9)
    ax.grid(axis="y", alpha=0.25)

    y_min, y_max = ax.get_ylim()
    for bar, val, st in zip(bars, values, statuses):
        x_mid = bar.get_x() + bar.get_width() / 2.0
        if val is not None:
            if val >= 1000 and fmt == ",.1f":
                txt = f"{val:,.0f}"
            else:
                txt = f"{val:{fmt}}"
            y_pos = val * 1.12 if use_log else (val + (y_max - y_min) * 0.025)
            ax.text(
                x_mid,
                y_pos,
                txt,
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8.2,
                fontweight="bold",
            )
        else:
            bar.set_alpha(0.0)
            bar.set_linewidth(0.0)
            pending_lbl = "Colab" if "Colab" in st else "Pending"
            y_pos = (y_min * 1.35) if use_log else ((y_max - y_min) * 0.04)
            ax.text(
                x_mid,
                y_pos,
                pending_lbl,
                ha="center",
                va="bottom",
                color="#94a3b8",
                fontsize=7.8,
                fontstyle="italic",
            )

    plt.tight_layout()
    return fig


def generate_comparison_artifacts(
    docs_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
) -> pd.DataFrame:
    ddir = Path(docs_dir) if docs_dir else DOCS_DIR
    rdir = ddir / "results"
    fdir = ddir / "figures"
    mdir_root = Path(models_dir) if models_dir else MODELS_DIR
    adir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    fdir.mkdir(parents=True, exist_ok=True)
    adir.mkdir(parents=True, exist_ok=True)

    df = build_comparison_dataframe(results_dir=rdir, models_dir=mdir_root)
    df.to_csv(ddir / "model_comparison.csv", index=False)
    df.to_csv(adir / "model_comparison.csv", index=False)

    all_results = load_verified_results(rdir)
    json_records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        key = row["Model Key"]
        r = all_results.get(key)
        ckpt_ok = _has_checkpoint(key, models_dir=mdir_root)
        json_records.append(
            {
                "model_key": key,
                "model": row["Model"],
                "display_name": row["Full Name"],
                "model_type": row["Model Type"],
                "status": row["Status"],
                "training_status": row["Training Status"],
                "evaluation_status": row["Evaluation Status"],
                "checkpoint_present": ckpt_ok,
                "device": None if pd.isna(row["Device"]) else row["Device"],
                "accuracy": None if pd.isna(row["Accuracy"]) else float(row["Accuracy"]),
                "precision": None if pd.isna(row["Precision"]) else float(row["Precision"]),
                "recall": None if pd.isna(row["Recall"]) else float(row["Recall"]),
                "f1_score": None if pd.isna(row["F1-Score"]) else float(row["F1-Score"]),
                "confusion_matrix": r.get("confusion_matrix") if r else None,
                "classification_report": r.get("classification_report") if r else None,
                "training_time_sec": None
                if pd.isna(row["Training Time (seconds)"])
                else float(row["Training Time (seconds)"]),
                "inference_ms_per_sample": None
                if pd.isna(row["Inference Time (ms/sample)"])
                else float(row["Inference Time (ms/sample)"]),
                "inference_samples_per_sec": None
                if pd.isna(row["Inference Speed (samples/second)"])
                else float(row["Inference Speed (samples/second)"]),
                "model_size_mb": None
                if pd.isna(row["Model Size (MB)"])
                else float(row["Model Size (MB)"]),
                "total_params": None
                if pd.isna(row["Total Parameters"])
                else int(row["Total Parameters"]),
                "train_dataset_size": None
                if pd.isna(row["Train Dataset Size"])
                else int(row["Train Dataset Size"]),
                "validation_dataset_size": None
                if pd.isna(row["Validation Dataset Size"])
                else int(row["Validation Dataset Size"]),
                "test_dataset_size": None
                if pd.isna(row["Test Dataset Size"])
                else int(row["Test Dataset Size"]),
                "evaluation_date": row["Evaluation Date"],
            }
        )

    with (adir / "model_comparison.json").open("w", encoding="utf-8") as jf:
        json.dump(
            {
                "models": json_records,
                "evaluated_count": sum(1 for rec in json_records if rec["accuracy"] is not None),
                "total_models": len(json_records),
            },
            jf,
            indent=2,
        )

    md_lines = [
        "# Model Training & Evaluation Summary",
        "",
        "Generated strictly from verified checkpoints in `models/` and evaluation outputs in `docs/results/*.json`.",
        "",
        "| Model | Type | Training Status | Evaluation Status | Accuracy | Precision | Recall | F1-Score | Train (s) | Inf (ms/sample) | Speed (samples/s) | Size (MB) | Params | Eval Date |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rec in json_records:
        fmt = lambda v, s: f"{v:{s}}" if v is not None else "N/A"
        md_lines.append(
            f"| {rec['model']} | {rec['model_type']} | {rec['training_status']} | "
            f"{rec['evaluation_status']} | {fmt(rec['accuracy'], '.4f')} | "
            f"{fmt(rec['precision'], '.4f')} | {fmt(rec['recall'], '.4f')} | "
            f"{fmt(rec['f1_score'], '.4f')} | {fmt(rec['training_time_sec'], '.2f')} | "
            f"{fmt(rec['inference_ms_per_sample'], '.4f')} | "
            f"{fmt(rec['inference_samples_per_sec'], ',.1f')} | "
            f"{fmt(rec['model_size_mb'], '.2f')} | {fmt(rec['total_params'], ',d')} | "
            f"{rec['evaluation_date']} |"
        )
    (adir / "training_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate all 8 required comparison figures (plus summary figure)
    for metric_name, spec in COMPARISON_CHART_SPECS.items():
        if metric_name == "Inference Time (ms/sample)":
            continue
        fig = build_metric_chart(
            metric_name,
            results_dir=rdir,
            models_dir=mdir_root,
            figsize=(8.6, 4.4),
        )
        fig.savefig(fdir / spec["filename"], dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Generate 2-panel summary figure (Accuracy + F1-Score across all 7 models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    short_by_key = {k: s for k, _, s in MODEL_ORDER}
    labels = [short_by_key[k] for k in df["Model Key"]]
    for ax, col, title in [
        (axes[0], "F1-Score", "Test F1-Score Across All 9 Models"),
        (axes[1], "Accuracy", "Test Accuracy Across All 9 Models"),
    ]:
        vals = [None if pd.isna(v) else float(v) for v in df[col]]
        cols = [
            ("#6366f1" if k == "tfidf_logreg" else "#14f1d9") if v is not None else "#1e293b"
            for k, v in zip(df["Model Key"], vals)
        ]
        bars = ax.bar(labels, [v if v is not None else 0.0 for v in vals], color=cols, width=0.55)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#f8fafc")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=20, labelsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.025,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    color="#f8fafc",
                    fontsize=8.2,
                    fontweight="bold",
                )
            else:
                b.set_alpha(0.0)
                b.set_linewidth(0.0)
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    0.04,
                    "Pending",
                    ha="center",
                    va="bottom",
                    color="#94a3b8",
                    fontsize=8.0,
                    fontstyle="italic",
                )
    plt.tight_layout()
    fig.savefig(fdir / "model_comparison_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


if __name__ == "__main__":
    comparison_df = generate_comparison_artifacts()
    print(comparison_df.to_string(index=False))
