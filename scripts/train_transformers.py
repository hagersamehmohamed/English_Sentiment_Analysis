"""Sequential, resumable transformer training and evaluation runner.

Implements Phase 3 and Phase 4 of the project pipeline:
- Uses existing ``data/splits/train.csv`` and ``data/splits/val.csv``.
- Preserves ``data/splits/test.csv`` strictly for final evaluation.
- Trains missing or incomplete models sequentially (never simultaneously).
- Resumes from Trainer checkpoints in ``.cache/trainer_<key>/`` if interrupted.
- Backs up any existing ``models/<key>/`` directory before saving new weights.
- Immediately saves ``models/<key>/``, ``docs/results/<key>.json``, and regenerates
  ``docs/`` and ``artifacts/`` comparison reports after each completed model.
- Requires CUDA GPU by default so full-dataset training is not accidentally started
  on a CPU-only laptop unless ``--allow-cpu`` is explicitly passed.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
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
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_comparison import generate_comparison_artifacts

DATA_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARCHIVE_DIR = MODELS_DIR / "archive"
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"
FIGURES_DIR = DOCS_DIR / "figures"

SEED = 42
MAX_LENGTH = 256
EPOCHS = 3
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 1
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

TRANSFORMER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "distilbert",
        "display_name": "DistilBERT (distilbert-base-uncased)",
        "short_name": "DistilBERT",
        "checkpoint": "distilbert-base-uncased",
        "fp16_if_cuda": True,
    },
    {
        "key": "bert",
        "display_name": "BERT-base (bert-base-uncased)",
        "short_name": "BERT-base",
        "checkpoint": "bert-base-uncased",
        "fp16_if_cuda": True,
    },
    {
        "key": "roberta",
        "display_name": "RoBERTa-base (roberta-base)",
        "short_name": "RoBERTa",
        "checkpoint": "roberta-base",
        "fp16_if_cuda": True,
    },
    {
        "key": "albert",
        "display_name": "ALBERT-base-v2 (albert-base-v2)",
        "short_name": "ALBERT",
        "checkpoint": "albert-base-v2",
        "fp16_if_cuda": True,
    },
    {
        "key": "electra",
        "display_name": "ELECTRA-small (google/electra-small-discriminator)",
        "short_name": "ELECTRA",
        "checkpoint": "google/electra-small-discriminator",
        "fp16_if_cuda": True,
    },
    {
        "key": "deberta",
        "display_name": "DeBERTa-v3-small (microsoft/deberta-v3-small)",
        "short_name": "DeBERTa-v3",
        "checkpoint": "microsoft/deberta-v3-small",
        "fp16_if_cuda": False,
    },
    {
        "key": "minilm",
        "display_name": "MiniLM-L12 (microsoft/MiniLM-L12-H384-uncased)",
        "short_name": "MiniLM",
        "checkpoint": "microsoft/MiniLM-L12-H384-uncased",
        "fp16_if_cuda": True,
    },
)


def is_complete_fair_checkpoint(model_key: str) -> bool:
    """Return True only if complete weights, tokenizer, and full-test JSON exist."""
    mdir = MODELS_DIR / model_key
    rpath = RESULTS_DIR / f"{model_key}.json"
    if not mdir.is_dir() or not rpath.is_file():
        return False
    has_cfg = (mdir / "config.json").is_file()
    has_weights = (mdir / "model.safetensors").is_file() or (mdir / "pytorch_model.bin").is_file()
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
    if not (has_cfg and has_weights and has_tok):
        return False
    try:
        res = json.loads(rpath.read_text(encoding="utf-8"))
        test_total = int(res.get("dataset_info", {}).get("test", {}).get("total", 0))
        return (not bool(res.get("cpu_fallback_active", True))) and test_total >= 20000
    except Exception:
        return False


def _compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def _find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    if not ckpt_dir.is_dir():
        return None
    ckpts = []
    for p in ckpt_dir.glob("checkpoint-*"):
        if p.is_dir():
            try:
                step = int(p.name.split("-")[-1])
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def train_and_evaluate_model(spec: dict[str, Any], force: bool = False) -> bool:
    """Train, verify, persist, and evaluate one transformer model sequentially."""
    model_key = spec["key"]
    checkpoint = spec["checkpoint"]
    display_name = spec["display_name"]
    short_name = spec["short_name"]

    if not force and is_complete_fair_checkpoint(model_key):
        print(f"[SKIP] '{model_key}' already has a verified full-split checkpoint and results JSON.")
        return True

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    set_seed(SEED)

    has_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    use_fp16 = bool(has_cuda and spec["fp16_if_cuda"])
    use_bf16 = bool(has_cuda and (not spec["fp16_if_cuda"]) and torch.cuda.is_bf16_supported())

    train_csv = DATA_SPLITS_DIR / "train.csv"
    val_csv = DATA_SPLITS_DIR / "val.csv"
    test_csv = DATA_SPLITS_DIR / "test.csv"
    for p in (train_csv, val_csv, test_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Required split file missing: {p}")

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    try:
        if model_key == "deberta":
            try:
                tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False)
            except Exception:
                from transformers import DebertaV2Tokenizer

                tokenizer = DebertaV2Tokenizer.from_pretrained(checkpoint, force_download=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False)

    def tok_fn(batch: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    hf_train = Dataset.from_pandas(df_train[["text", "label"]], preserve_index=False).map(
        tok_fn, batched=True, remove_columns=["text"]
    )
    hf_val = Dataset.from_pandas(df_val[["text", "label"]], preserve_index=False).map(
        tok_fn, batched=True, remove_columns=["text"]
    )
    hf_test = Dataset.from_pandas(df_test[["text", "label"]], preserve_index=False).map(
        tok_fn, batched=True, remove_columns=["text"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=2,
        id2label={0: "Negative", 1: "Positive"},
        label2id={"Negative": 0, "Positive": 1},
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trainer_ckpt_dir = PROJECT_ROOT / ".cache" / f"trainer_{model_key}"
    staging_dir = PROJECT_ROOT / ".cache" / f"staging_{model_key}"
    model_save_dir = MODELS_DIR / model_key
    trainer_ckpt_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(trainer_ckpt_dir),
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE * 2,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "logging_steps": 100,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "seed": SEED,
        "report_to": "none",
    }
    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = WARMUP_RATIO
    elif "warmup_steps" in ta_sig:
        ta_kwargs["warmup_steps"] = WARMUP_RATIO
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_sig}
    training_args = TrainingArguments(**ta_kwargs)

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": hf_train,
        "eval_dataset": hf_val,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": _compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    resume_ckpt = _find_latest_checkpoint(trainer_ckpt_dir)
    print(f"[TRAIN] {display_name} on {device_name} (resume={resume_ckpt})...")
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    training_time_sec = time.perf_counter() - t0

    val_raw = trainer.evaluate(hf_val)
    val_metrics = {
        k: float(val_raw.get(f"eval_{k}", 0.0))
        for k in ("accuracy", "precision", "recall", "f1")
    }

    t_inf0 = time.perf_counter()
    test_output = trainer.predict(hf_test)
    inference_time_sec = time.perf_counter() - t_inf0
    inference_ms_per_sample = (inference_time_sec / len(df_test)) * 1000.0

    test_logits = test_output.predictions
    test_preds = np.argmax(test_logits, axis=-1)
    y_test = df_test["label"].values
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, test_preds)),
        "precision": float(precision_score(y_test, test_preds, zero_division=0)),
        "recall": float(recall_score(y_test, test_preds, zero_division=0)),
        "f1": float(f1_score(y_test, test_preds, zero_division=0)),
    }
    cm = confusion_matrix(y_test, test_preds)
    cls_report = classification_report(
        y_test, test_preds, target_names=["Negative", "Positive"], digits=4, output_dict=True
    )

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(staging_dir))
    tokenizer.save_pretrained(str(staging_dir))
    train_cfg = {
        "model_key": model_key,
        "checkpoint": checkpoint,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "device": device_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (staging_dir / "training_config.json").write_text(
        json.dumps(train_cfg, indent=2), encoding="utf-8"
    )

    if model_save_dir.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_dir = MODEL_ARCHIVE_DIR / f"{model_key}_backup_{ts}"
        shutil.move(str(model_save_dir), str(backup_dir))
        print(f"[BACKUP] Archived previous checkpoint to {backup_dir}")

    shutil.move(str(staging_dir), str(model_save_dir))
    shutil.rmtree(trainer_ckpt_dir, ignore_errors=True)

    size_mb = sum(p.stat().st_size for p in model_save_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    result_payload = {
        "model_key": model_key,
        "display_name": display_name,
        "short_name": short_name,
        "checkpoint": checkpoint,
        "model_type": "transformer",
        "device": device_name,
        "cpu_fallback_active": False,
        "evaluation_scope": "Full fair test split",
        "seed": SEED,
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dataset_info": {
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
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "training_time_sec": round(float(training_time_sec), 3),
        "inference_time_sec": round(float(inference_time_sec), 4),
        "inference_ms_per_sample": round(float(inference_ms_per_sample), 4),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "model_size_mb": round(float(size_mb), 3),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (RESULTS_DIR / f"{model_key}.json").write_text(
        json.dumps(result_payload, indent=2), encoding="utf-8"
    )
    generate_comparison_artifacts()

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[DONE] {model_key}: Acc={test_metrics['accuracy']:.4f}, "
        f"F1={test_metrics['f1']:.4f}, saved to {model_save_dir}"
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sequentially train and evaluate missing/incomplete transformer models."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model keys to run (default: all 6).",
    )
    parser.add_argument("--force", action="store_true", help="Retrain even if fair checkpoint exists.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running without CUDA GPU (not recommended for full 19,921-row training).",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        print(
            "ERROR: No CUDA GPU detected (torch.cuda.is_available() == False).\n"
            "Full 3-epoch training across 19,921 IMDB reviews on CPU takes ~15-45 hours per model.\n"
            "Run notebooks 01-06 or this script on Google Colab T4 GPU (or pass --allow-cpu to override).",
            file=sys.stderr,
        )
        return 2

    selected = set(args.models) if args.models else {s["key"] for s in TRANSFORMER_SPECS}
    for spec in TRANSFORMER_SPECS:
        if spec["key"] in selected:
            train_and_evaluate_model(spec, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
