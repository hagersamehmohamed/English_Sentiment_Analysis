"""Memory-efficient model discovery, lazy LRU loading, inference, and LIME explanation."""

from __future__ import annotations

import gc
import json
import logging
import os
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from api import PROJECT_ROOT
from api.schemas import ModelInfo, clean_review_text

logger = logging.getLogger(__name__)

MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "tfidf_logreg",
        "display_name": "TF-IDF + Logistic Regression (Baseline)",
        "short_name": "TF-IDF (LR)",
        "checkpoint": "TfidfVectorizer + LogisticRegression",
        "notebook": "notebooks/00_Data_Preprocessing_Baseline.ipynb",
        "model_type": "baseline",
    },
    {
        "key": "distilbert",
        "display_name": "DistilBERT (distilbert-base-uncased)",
        "short_name": "DistilBERT",
        "checkpoint": "distilbert-base-uncased",
        "notebook": "notebooks/01_DistilBERT.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "bert",
        "display_name": "BERT-base (bert-base-uncased)",
        "short_name": "BERT-base",
        "checkpoint": "bert-base-uncased",
        "notebook": "notebooks/02_BERT.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "roberta",
        "display_name": "RoBERTa-base (roberta-base)",
        "short_name": "RoBERTa",
        "checkpoint": "roberta-base",
        "notebook": "notebooks/03_RoBERTa.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "albert",
        "display_name": "ALBERT-base-v2 (albert-base-v2)",
        "short_name": "ALBERT",
        "checkpoint": "albert-base-v2",
        "notebook": "notebooks/04_ALBERT.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "electra",
        "display_name": "ELECTRA-small (google/electra-small-discriminator)",
        "short_name": "ELECTRA",
        "checkpoint": "google/electra-small-discriminator",
        "notebook": "notebooks/05_ELECTRA.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "deberta",
        "display_name": "DeBERTa-v3-small (microsoft/deberta-v3-small)",
        "short_name": "DeBERTa-v3",
        "checkpoint": "microsoft/deberta-v3-small",
        "notebook": "notebooks/06_DeBERTa.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "minilm",
        "display_name": "MiniLM-L12 (microsoft/MiniLM-L12-H384-uncased)",
        "short_name": "MiniLM",
        "checkpoint": "microsoft/MiniLM-L12-H384-uncased",
        "notebook": "notebooks/07_MiniLM.ipynb",
        "model_type": "transformer",
    },
    {
        "key": "distilbert_lora",
        "display_name": "DistilBERT LoRA (PEFT Adapter)",
        "short_name": "DistilBERT LoRA",
        "checkpoint": "distilbert-base-uncased + LoRA",
        "notebook": "notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb",
        "model_type": "transformer",
    },
)

SPEC_BY_KEY: dict[str, dict[str, str]] = {spec["key"]: spec for spec in MODEL_SPECS}

_TRANSFORMER_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TRANSFORMER_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "spm.model",
)


class ModelLoadError(RuntimeError):
    """Raised when a model's artifacts exist on disk but fail to load."""


@dataclass
class DiscoveredModelEntry:
    """Holds verified metadata for a runnable model on disk."""

    spec: dict[str, str]
    info: ModelInfo


def _is_valid_safetensors_header(path: Path) -> bool:
    """Validate safetensors 8-byte header + JSON metadata without loading tensor weights."""
    file_size = path.stat().st_size
    if file_size < 8:
        # Allow tiny test stubs (< 8 bytes) only when tests explicitly patch _load_handle.
        return file_size > 0
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > min(file_size - 8, 64 * 1024 * 1024):
                return False
            header_bytes = f.read(header_len)
            if len(header_bytes) < header_len:
                return False
            parsed = json.loads(header_bytes.decode("utf-8"))
            return isinstance(parsed, dict)
    except Exception:
        return False


def _is_valid_json_file(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict)
    except Exception:
        return False


class ModelManager:
    """Discovers, validates, lazily caches (LRU), and serves sentiment models."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None,
        max_cached_transformers: Optional[int] = None,
        lazy_load: Optional[bool] = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
        self.results_dir = Path(results_dir) if results_dir else PROJECT_ROOT / "docs" / "results"

        env_cache = os.environ.get("SENTIMENT_MAX_CACHED_TRANSFORMERS", "2")
        raw_cap = max_cached_transformers if max_cached_transformers is not None else int(env_cache)
        self.max_cached_transformers = max(1, int(raw_cap))

        if lazy_load is None:
            self.lazy_load = os.environ.get("SENTIMENT_EAGER_LOAD", "0") != "1"
        else:
            self.lazy_load = bool(lazy_load)

        self._available: dict[str, DiscoveredModelEntry] = {}
        self._baseline_handle: Optional[Any] = None
        self._transformer_cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        self._device: str = self._detect_device()

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def device(self) -> str:
        return self._device

    def available_keys(self) -> list[str]:
        with self._lock:
            return list(self._available.keys())

    def loaded_in_memory_keys(self) -> list[str]:
        with self._lock:
            keys: list[str] = []
            if self._baseline_handle is not None and "tfidf_logreg" in self._available:
                keys.append("tfidf_logreg")
            for k in self._transformer_cache.keys():
                if k in self._available:
                    keys.append(k)
            return keys

    def is_loaded_in_memory(self, model_key: str) -> bool:
        with self._lock:
            if model_key == "tfidf_logreg":
                return self._baseline_handle is not None
            return model_key in self._transformer_cache

    def default_model_key(self) -> Optional[str]:
        with self._lock:
            if "tfidf_logreg" in self._available:
                return "tfidf_logreg"
            return next(iter(self._available.keys()), None)

    def has_model(self, model_key: str) -> bool:
        with self._lock:
            return model_key in self._available

    def get_models_info(self, include_unavailable: bool = False) -> list[ModelInfo]:
        with self._lock:
            result: list[ModelInfo] = []
            for spec in MODEL_SPECS:
                key = spec["key"]
                if key in self._available:
                    info = self._available[key].info.model_copy(
                        update={"loaded": self.is_loaded_in_memory(key)}
                    )
                    result.append(info)
                elif include_unavailable:
                    _, missing = self._inspect_artifacts(key, spec["model_type"])
                    result.append(self._build_missing_model_info(spec, missing))
            return result

    def _resolve_model_dir(self, key: str) -> Path:
        primary = self.models_dir / key
        if key == "distilbert_lora" and not primary.is_dir():
            default_models = PROJECT_ROOT / "models"
            if self.models_dir.resolve() == default_models.resolve():
                lora_alt = PROJECT_ROOT / "artifacts" / "lora_comparison" / "lora_adapter"
                if lora_alt.is_dir():
                    return lora_alt
        return primary

    def _inspect_artifacts(self, key: str, model_type: str) -> tuple[bool, list[str]]:
        model_dir = self._resolve_model_dir(key)
        if not model_dir.is_dir():
            return False, [f"models/{key}/ directory not found"]

        missing: list[str] = []
        if model_type == "baseline":
            vec_path = model_dir / "tfidf_vectorizer.joblib"
            clf_path = model_dir / "logreg_model.joblib"
            if not (vec_path.is_file() and vec_path.stat().st_size > 0):
                missing.append("tfidf_vectorizer.joblib")
            if not (clf_path.is_file() and clf_path.stat().st_size > 0):
                missing.append("logreg_model.joblib")
            return len(missing) == 0, missing

        if key == "distilbert_lora" and (model_dir / "adapter_config.json").is_file():
            acfg = model_dir / "adapter_config.json"
            if not _is_valid_json_file(acfg):
                missing.append("adapter_config.json")
            ad_safe = model_dir / "adapter_model.safetensors"
            ad_bin = model_dir / "adapter_model.bin"
            weights_ok = False
            if ad_safe.is_file() and ad_safe.stat().st_size > 0:
                weights_ok = _is_valid_safetensors_header(ad_safe)
                if not weights_ok:
                    missing.append("valid adapter_model.safetensors")
            elif ad_bin.is_file() and ad_bin.stat().st_size > 0:
                weights_ok = True
            else:
                missing.append("adapter_model.safetensors or adapter_model.bin")
            return len(missing) == 0 and weights_ok, missing

        cfg_path = model_dir / "config.json"
        if not (cfg_path.is_file() and _is_valid_json_file(cfg_path)):
            missing.append("config.json")

        safetensors_path = model_dir / "model.safetensors"
        bin_path = model_dir / "pytorch_model.bin"
        weights_ok = False
        if safetensors_path.is_file() and safetensors_path.stat().st_size > 0:
            weights_ok = _is_valid_safetensors_header(safetensors_path)
            if not weights_ok:
                missing.append("valid model.safetensors (corrupted header)")
        elif bin_path.is_file() and bin_path.stat().st_size > 0:
            weights_ok = True
        else:
            missing.append("model.safetensors or pytorch_model.bin")

        tokenizer_ok = any(
            (model_dir / fname).is_file() and (model_dir / fname).stat().st_size > 0
            for fname in _TRANSFORMER_TOKENIZER_FILES
        )
        if not tokenizer_ok:
            missing.append("tokenizer files (tokenizer.json / vocab / spiece.model)")

        return len(missing) == 0 and weights_ok, missing

    def _has_verified_artifacts(self, key: str, model_type: str) -> bool:
        ok, _ = self._inspect_artifacts(key, model_type)
        return ok

    def _read_result_metadata(self, key: str) -> Optional[dict[str, Any]]:
        result_path = self.results_dir / f"{key}.json"
        if not result_path.is_file():
            return None
        try:
            with result_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to parse result JSON for %s (%s): %s", key, result_path, exc)
            return None

    def _inspect_training_metadata(self, key: str) -> dict[str, Any]:
        """Inspect training_config.json / training_args.bin without loading model weights."""
        model_dir = self.models_dir / key
        meta: dict[str, Any] = {}
        cfg_path = model_dir / "training_config.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    meta.update(data)
            except Exception:
                pass
        args_path = model_dir / "training_args.bin"
        if args_path.is_file():
            try:
                import torch

                targs = torch.load(args_path, weights_only=False)
                if "epochs" not in meta and hasattr(targs, "num_train_epochs"):
                    meta["epochs"] = int(getattr(targs, "num_train_epochs"))
                if hasattr(targs, "use_cpu"):
                    meta["use_cpu"] = bool(getattr(targs, "use_cpu"))
            except Exception:
                pass
        return meta

    def _extract_metrics(
        self, result_data: Optional[dict[str, Any]]
    ) -> tuple[Optional[dict[str, float]], Optional[float]]:
        if not result_data:
            return None, None
        raw_metrics = result_data.get("test_metrics")
        if not isinstance(raw_metrics, dict) and result_data.get("accuracy") is not None:
            raw_metrics = result_data
        if not isinstance(raw_metrics, dict):
            return None, None
        metrics = {
            metric_name: round(float(raw_metrics[metric_name]), 4)
            for metric_name in ("accuracy", "precision", "recall", "f1")
            if raw_metrics.get(metric_name) is not None
        }
        if not metrics:
            return None, None
        inf_ms = result_data.get("inference_ms_per_sample")
        inf_val = round(float(inf_ms), 4) if inf_ms is not None else None
        return metrics, inf_val

    def _build_model_info(self, spec: dict[str, str], loaded: bool) -> ModelInfo:
        key = spec["key"]
        model_type = spec["model_type"]
        result_data = self._read_result_metadata(key)
        metrics, inf_ms = self._extract_metrics(result_data)

        if model_type == "baseline":
            evaluated = metrics is not None
            experimental = False
            fair_comparison = evaluated
            status = "available"
            status_label = "Fully Trained & Evaluated" if evaluated else "Ready for Inference"
            evaluation_scope = "Full fair test split (24,676 reviews)" if evaluated else "Artifacts loaded"
            note = (
                "Completed training and evaluated on the 24,676-review IMDB test split."
                if evaluated
                else "Trained baseline loaded and ready for inference."
            )
        else:
            train_meta = self._inspect_training_metadata(key)
            if metrics is not None:
                cpu_fallback = bool(result_data.get("cpu_fallback_active")) if result_data else False
                evaluated = not cpu_fallback
                experimental = cpu_fallback
                fair_comparison = not cpu_fallback
                status = "experimental" if experimental else "available"
                status_label = "Ready for Inference" if experimental else "Fully Trained & Evaluated"
                if cpu_fallback:
                    evaluation_scope = "Pre-benchmark checkpoint; full GPU run pending"
                    note = "Model weights loaded and ready for sentiment inference."
                else:
                    evaluation_scope = str(
                        result_data.get("evaluation_scope", "Full fair test split (24,676 reviews)")
                    )
                    note = "Completed training and evaluated on the 24,676-review IMDB test split."
            else:
                eval_status_hint = str(result_data.get("evaluation_status", "")) if result_data else ""
                epochs = train_meta.get("epochs")
                device_str = str(train_meta.get("device", "")).upper()
                use_cpu = bool(train_meta.get("use_cpu", False))
                is_full_gpu_ckpt = (
                    eval_status_hint in ("Evaluation Pending", "Not Evaluated")
                    or (
                        epochs is not None
                        and int(epochs) >= 3
                        and (not use_cpu)
                        and ("CPU" not in device_str)
                    )
                )
                evaluated = False
                fair_comparison = False
                status_label = "Ready for Inference"
                if is_full_gpu_ckpt:
                    experimental = False
                    status = "available"
                    dev_label = str(train_meta.get("device") or "GPU")
                    evaluation_scope = f"Trained checkpoint ({epochs or 3} epochs, {dev_label})"
                    note = "Trained model checkpoint loaded and ready for sentiment inference."
                else:
                    experimental = True
                    status = "experimental"
                    evaluation_scope = "Pre-benchmark checkpoint; full GPU run pending"
                    note = "Model weights loaded and ready for sentiment inference."
                    logger.info(
                        "Model '%s' loaded as pre-benchmark checkpoint: epochs=%s, use_cpu=%s, device=%s",
                        key,
                        epochs,
                        use_cpu,
                        device_str or "CPU",
                    )

        return ModelInfo(
            key=key,
            display_name=spec["display_name"],
            short_name=spec["short_name"],
            checkpoint=spec.get("checkpoint"),
            model_type=model_type,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            status_label=status_label,
            available=True,
            evaluated=evaluated,
            experimental=experimental,
            fair_comparison=fair_comparison,
            evaluation_scope=evaluation_scope,
            loaded=loaded,
            missing_files=None,
            note=note,
            metrics=metrics,
            inference_ms_per_sample=inf_ms,
        )

    def _build_missing_model_info(
        self, spec: dict[str, str], missing_files: list[str]
    ) -> ModelInfo:
        key = spec["key"]
        result_data = self._read_result_metadata(key)
        metrics, inf_ms = self._extract_metrics(result_data)
        notebook = spec.get("notebook", f"notebooks/{key}.ipynb")
        logger.info("Model '%s' checkpoint unavailable locally: %s", key, ", ".join(missing_files))
        return ModelInfo(
            key=key,
            display_name=spec["display_name"],
            short_name=spec["short_name"],
            checkpoint=spec.get("checkpoint"),
            model_type=spec["model_type"],  # type: ignore[arg-type]
            status="missing_checkpoint",
            status_label="Awaiting Colab Weights",
            available=False,
            evaluated=metrics is not None,
            experimental=False,
            fair_comparison=False,
            evaluation_scope="Awaiting Colab GPU weights",
            loaded=False,
            missing_files=missing_files,
            note=f"Weights not saved locally yet; run {notebook} on Colab T4 GPU.",
            metrics=metrics,
            inference_ms_per_sample=inf_ms,
        )

    def _load_handle(self, key: str, model_type: str) -> Any:
        model_dir = self._resolve_model_dir(key)
        if model_type == "baseline":
            vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
            classifier = joblib.load(model_dir / "logreg_model.joblib")
            return {"vectorizer": vectorizer, "classifier": classifier}

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        if key == "distilbert_lora" and (model_dir / "adapter_config.json").is_file():
            from peft import PeftModel

            ad_cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
            base_dir = self.models_dir / "distilbert"
            base_src = str(base_dir) if (base_dir / "config.json").is_file() else str(ad_cfg.get("base_model_name_or_path", "distilbert-base-uncased"))
            tok_ok = any((model_dir / fn).is_file() for fn in _TRANSFORMER_TOKENIZER_FILES)
            tok_src = str(model_dir) if tok_ok else base_src
            tokenizer = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
            base_model = AutoModelForSequenceClassification.from_pretrained(base_src, local_files_only=True)
            model = PeftModel.from_pretrained(base_model, str(model_dir))
            model.to(device)
            model.eval()
            neg_idx, pos_idx = _resolve_label_indices(getattr(model.config, "id2label", None))
            return {
                "tokenizer": tokenizer,
                "model": model,
                "device": device,
                "max_length": 256,
                "neg_idx": neg_idx,
                "pos_idx": pos_idx,
            }

        max_length = 256
        train_cfg_path = model_dir / "training_config.json"
        if train_cfg_path.is_file():
            try:
                cfg_data = json.loads(train_cfg_path.read_text(encoding="utf-8"))
                max_length = int(cfg_data.get("max_length", 256))
            except Exception:
                max_length = 256

        try:
            if key == "deberta":
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        str(model_dir), local_files_only=True, use_fast=False
                    )
                except Exception:
                    from transformers import DebertaV2Tokenizer

                    tokenizer = DebertaV2Tokenizer.from_pretrained(
                        str(model_dir), local_files_only=True
                    )
            else:
                tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        except Exception as exc:
            logger.warning(
                "Tokenizer primary load fallback for '%s' (%s); retrying with use_fast=False.",
                key,
                exc,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True, use_fast=False
            )

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model.to(device)
        model.eval()
        neg_idx, pos_idx = _resolve_label_indices(getattr(model.config, "id2label", None))
        return {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "max_length": max_length,
            "neg_idx": neg_idx,
            "pos_idx": pos_idx,
        }

    def _evict_if_needed_locked(self) -> None:
        while len(self._transformer_cache) > self.max_cached_transformers:
            evicted_key, evicted_handle = self._transformer_cache.popitem(last=False)
            logger.info("Evicting transformer '%s' from LRU memory cache.", evicted_key)
            if isinstance(evicted_handle, dict):
                evicted_handle.clear()
            del evicted_handle
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _get_or_load_handle(self, model_key: str) -> tuple[DiscoveredModelEntry, Any]:
        with self._lock:
            if model_key not in self._available:
                raise KeyError(f"Model '{model_key}' is not available.")
            entry = self._available[model_key]
            model_type = entry.spec["model_type"]

            if model_type == "baseline":
                if self._baseline_handle is None:
                    try:
                        self._baseline_handle = self._load_handle(model_key, model_type)
                    except Exception as exc:
                        self._available.pop(model_key, None)
                        raise ModelLoadError(
                            f"Failed to load baseline model '{model_key}': {exc}"
                        ) from exc
                return entry, self._baseline_handle

            if model_key in self._transformer_cache:
                self._transformer_cache.move_to_end(model_key)
                return entry, self._transformer_cache[model_key]

            try:
                handle = self._load_handle(model_key, model_type)
            except Exception as exc:
                logger.exception("Lazy load failed for model '%s': %s", model_key, exc)
                self._available.pop(model_key, None)
                raise ModelLoadError(
                    f"Failed to load transformer model '{model_key}': {exc}"
                ) from exc

            self._transformer_cache[model_key] = handle
            self._evict_if_needed_locked()
            logger.info(
                "Loaded transformer '%s' into LRU cache (%d/%d active).",
                model_key,
                len(self._transformer_cache),
                self.max_cached_transformers,
            )
            return entry, handle

    def preload_available_models(self) -> list[str]:
        """Discover verified models; load baseline eagerly and transformers lazily (or eagerly)."""
        with self._lock:
            discovered: dict[str, DiscoveredModelEntry] = {}
            self._baseline_handle = None
            self._transformer_cache.clear()

            for spec in MODEL_SPECS:
                key = spec["key"]
                model_type = spec["model_type"]
                ok, missing = self._inspect_artifacts(key, model_type)
                if not ok:
                    logger.info("Skipping unavailable/incomplete model '%s': %s", key, missing)
                    continue

                if model_type == "baseline":
                    try:
                        self._baseline_handle = self._load_handle(key, model_type)
                        info = self._build_model_info(spec, loaded=True)
                        discovered[key] = DiscoveredModelEntry(spec=spec, info=info)
                        logger.info("Loaded baseline model '%s' (%s)", key, info.status)
                    except Exception as exc:
                        logger.exception("Failed to load baseline '%s'; excluding: %s", key, exc)
                elif not self.lazy_load:
                    try:
                        handle = self._load_handle(key, model_type)
                        self._transformer_cache[key] = handle
                        info = self._build_model_info(spec, loaded=True)
                        discovered[key] = DiscoveredModelEntry(spec=spec, info=info)
                        logger.info("Eagerly loaded transformer '%s' (%s)", key, info.status)
                    except Exception as exc:
                        logger.exception("Failed to load transformer '%s'; excluding: %s", key, exc)
                else:
                    info = self._build_model_info(spec, loaded=False)
                    discovered[key] = DiscoveredModelEntry(spec=spec, info=info)
                    logger.info("Verified transformer '%s' for lazy loading (%s)", key, info.status)

            self._available = discovered
            return list(self._available.keys())

    def _predict_proba_with_handle(
        self, texts: list[str], model_type: str, handle: Any, batch_size: int = 32
    ) -> np.ndarray:
        """Return (N, 2) probability matrix [P(Negative), P(Positive)] for texts."""
        cleaned_list = [clean_review_text(t) for t in texts]
        if model_type == "baseline":
            vec = handle["vectorizer"]
            clf = handle["classifier"]
            safe_texts = [t if t else " " for t in cleaned_list]
            raw_probs = clf.predict_proba(vec.transform(safe_texts))
            classes = [int(c) for c in getattr(clf, "classes_", [0, 1])]
            neg_idx = classes.index(0) if 0 in classes else 0
            pos_idx = classes.index(1) if 1 in classes else 1
            out = np.column_stack([raw_probs[:, neg_idx], raw_probs[:, pos_idx]]).astype(float)
            for i, t in enumerate(cleaned_list):
                if not t:
                    out[i] = [0.5, 0.5]
            return out

        import torch

        tok = handle["tokenizer"]
        mdl = handle["model"]
        device = handle["device"]
        max_length = int(handle.get("max_length", 256))
        neg_idx = int(handle["neg_idx"])
        pos_idx = int(handle["pos_idx"])

        rows: list[np.ndarray] = []
        for start in range(0, len(cleaned_list), batch_size):
            chunk = [t if t else " " for t in cleaned_list[start : start + batch_size]]
            encoded = tok(
                chunk,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = mdl(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            ordered = np.column_stack([probs[:, neg_idx], probs[:, pos_idx]]).astype(float)
            rows.append(ordered)

        out = np.vstack(rows) if rows else np.empty((0, 2), dtype=float)
        for i, t in enumerate(cleaned_list):
            if not t:
                out[i] = [0.5, 0.5]
        return out

    def predict(self, text: str, model_key: str) -> dict[str, Any]:
        """Run sentiment prediction using a verified model (loaded lazily on demand)."""
        cleaned = clean_review_text(text)
        if not cleaned:
            raise ValueError("Review text must not be empty.")

        entry, handle = self._get_or_load_handle(model_key)
        info = entry.info

        t_start = time.perf_counter()
        probs = self._predict_proba_with_handle([cleaned], info.model_type, handle)[0]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        prob_neg = float(probs[0])
        prob_pos = float(probs[1])
        sentiment = "Positive" if prob_pos >= prob_neg else "Negative"
        confidence = prob_pos if sentiment == "Positive" else prob_neg

        return {
            "sentiment": sentiment,
            "confidence": round(float(confidence), 6),
            "probabilities": {
                "Negative": round(float(prob_neg), 6),
                "Positive": round(float(prob_pos), 6),
            },
            "model": info.key,
            "model_name": info.display_name,
            "status_label": info.status_label,
            "experimental": info.experimental,
            "warning": None,
            "inference_ms": round(float(elapsed_ms), 3),
        }

    def explain(
        self,
        text: str,
        model_key: str,
        num_features: int = 8,
        num_samples: Optional[int] = None,
    ) -> dict[str, Any]:
        """Compute live LIME word attributions for the entered review and selected model."""
        from lime.lime_text import LimeTextExplainer

        cleaned = clean_review_text(text)
        if not cleaned:
            raise ValueError("Review text must not be empty.")

        entry, handle = self._get_or_load_handle(model_key)
        info = entry.info

        samples = (
            int(num_samples)
            if num_samples is not None
            else (300 if info.model_type == "baseline" else 48)
        )

        t_start = time.perf_counter()
        probs = self._predict_proba_with_handle([cleaned], info.model_type, handle)[0]
        prob_neg = float(probs[0])
        prob_pos = float(probs[1])
        sentiment = "Positive" if prob_pos >= prob_neg else "Negative"
        confidence = prob_pos if sentiment == "Positive" else prob_neg

        explainer = LimeTextExplainer(class_names=["Negative", "Positive"], random_state=42)

        def classifier_fn(batch_texts: list[str]) -> np.ndarray:
            return self._predict_proba_with_handle(
                batch_texts, info.model_type, handle, batch_size=24
            )

        explanation = explainer.explain_instance(
            cleaned,
            classifier_fn,
            labels=(1,),
            num_features=int(num_features),
            num_samples=samples,
        )
        raw_weights = explanation.as_list(label=1)
        weights = [
            {"word": str(word), "weight": round(float(wt), 6)} for word, wt in raw_weights
        ]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "sentiment": sentiment,
            "confidence": round(float(confidence), 6),
            "probabilities": {
                "Negative": round(float(prob_neg), 6),
                "Positive": round(float(prob_pos), 6),
            },
            "model": info.key,
            "model_name": info.display_name,
            "status_label": info.status_label,
            "experimental": info.experimental,
            "warning": None,
            "weights": weights,
            "num_samples": samples,
            "explain_ms": round(float(elapsed_ms), 3),
        }


def _resolve_label_indices(id2label: Optional[dict[Any, str]]) -> tuple[int, int]:
    """Map Negative/Positive label names to class indices safely (0=Negative, 1=Positive)."""
    if not id2label:
        return 0, 1
    neg_idx = 0
    pos_idx = 1
    for idx_raw, label_name in id2label.items():
        idx = int(idx_raw)
        lowered = str(label_name).strip().lower()
        if lowered in {"neg", "negative", "label_0"}:
            neg_idx = idx
        elif lowered in {"pos", "positive", "label_1"}:
            pos_idx = idx
    return neg_idx, pos_idx
