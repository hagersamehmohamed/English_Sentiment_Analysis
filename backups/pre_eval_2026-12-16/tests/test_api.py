"""Automated tests for the English Sentiment Analysis FastAPI backend."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import sanitize_windows_sslkeylogfile
from api.app import app, create_app
from api.model_manager import ModelManager


class SentimentAPITests(unittest.TestCase):
    """End-to-end API tests using FastAPI TestClient against verified local artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._client_ctx = TestClient(app)
        cls.client = cls._client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_ctx.__exit__(None, None, None)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("application/json", resp.headers.get("content-type", ""))
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["models_loaded"], 8)
        self.assertEqual(
            data["available_models"],
            ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "minilm", "distilbert_lora"],
        )

    def test_models_listing_availability_vs_evaluation(self) -> None:
        resp = self.client.get("/models")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 8)
        self.assertEqual(data["default_model"], "tfidf_logreg")

        by_key = {m["key"]: m for m in data["models"]}
        self.assertEqual(
            set(by_key.keys()),
            {"tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "minilm", "distilbert_lora"},
        )
        self.assertNotIn("deberta", by_key)

        for eval_key in ("tfidf_logreg", "distilbert", "electra", "distilbert_lora"):
            m = by_key[eval_key]
            self.assertEqual(m["status"], "available")
            self.assertEqual(m["status_label"], "Fully Trained & Evaluated")
            self.assertTrue(m["available"])
            self.assertTrue(m["evaluated"])
            self.assertFalse(m["experimental"])
            self.assertTrue(m["fair_comparison"])
            self.assertIsNotNone(m["metrics"])
        self.assertTrue(by_key["tfidf_logreg"]["loaded"])

        bert = by_key["bert"]
        self.assertEqual(bert["status"], "experimental")
        self.assertEqual(bert["status_label"], "Ready for Inference")
        self.assertTrue(bert["available"])
        self.assertFalse(bert["evaluated"])
        self.assertTrue(bert["experimental"])
        self.assertFalse(bert["fair_comparison"])

        for pending_eval_key in ("roberta", "albert", "minilm"):
            pm = by_key[pending_eval_key]
            self.assertEqual(pm["status"], "available")
            self.assertEqual(pm["status_label"], "Ready for Inference")
            self.assertTrue(pm["available"])
            self.assertFalse(pm["evaluated"])
            self.assertFalse(pm["experimental"])
            self.assertFalse(pm["fair_comparison"])
            self.assertIsNone(pm["metrics"])

    def test_models_catalog_includes_unavailable_when_requested(self) -> None:
        resp = self.client.get("/models?include_unavailable=true")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 9)
        by_key = {m["key"]: m for m in data["models"]}
        self.assertEqual(
            list(by_key.keys()),
            ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta", "minilm", "distilbert_lora"],
        )
        item = by_key["deberta"]
        self.assertEqual(item["status"], "missing_checkpoint")
        self.assertEqual(item["status_label"], "Awaiting Colab Weights")
        self.assertFalse(item["available"])
        self.assertFalse(item["loaded"])
        self.assertTrue(item["missing_files"])

    def test_explain_endpoint_live_lime_across_models(self) -> None:
        tfidf_resp = self.client.post(
            "/explain",
            json={
                "text": "This movie was absolutely wonderful! Brilliant acting and engaging plot.",
                "model": "tfidf_logreg",
                "num_features": 6,
                "num_samples": 80,
            },
        )
        self.assertEqual(tfidf_resp.status_code, 200)
        tdata = tfidf_resp.json()
        self.assertEqual(tdata["model"], "tfidf_logreg")
        self.assertEqual(tdata["sentiment"], "Positive")
        self.assertIsNone(tdata["warning"])
        self.assertGreater(len(tdata["weights"]), 0)

        distil_resp = self.client.post(
            "/explain",
            json={
                "text": "Worst movie ever. Boring plot and terrible acting.",
                "model": "distilbert",
                "num_features": 5,
                "num_samples": 24,
            },
        )
        self.assertEqual(distil_resp.status_code, 200)
        ddata = distil_resp.json()
        self.assertEqual(ddata["model"], "distilbert")
        self.assertEqual(ddata["sentiment"], "Negative")
        self.assertIsNone(ddata["warning"])
        self.assertGreater(len(ddata["weights"]), 0)

        models_after = self.client.get("/models").json()["models"]
        distil_after = next(m for m in models_after if m["key"] == "distilbert")
        self.assertTrue(distil_after["loaded"])

        bad_model_resp = self.client.post(
            "/explain",
            json={"text": "Great movie!", "model": "deberta"},
        )
        self.assertEqual(bad_model_resp.status_code, 400)
        self.assertEqual(bad_model_resp.json()["error"], "model_not_available")

    def test_predict_valid_tfidf_logreg(self) -> None:
        pos_resp = self.client.post(
            "/predict",
            json={
                "text": "This movie was absolutely wonderful! The story was engaging and the acting was superb.",
                "model": "tfidf_logreg",
            },
        )
        self.assertEqual(pos_resp.status_code, 200)
        pos_data = pos_resp.json()
        self.assertEqual(pos_data["sentiment"], "Positive")
        self.assertGreater(pos_data["confidence"], 0.5)
        self.assertEqual(pos_data["model"], "tfidf_logreg")
        self.assertFalse(pos_data["experimental"])
        self.assertIsNone(pos_data["warning"])
        self.assertAlmostEqual(
            pos_data["probabilities"]["Positive"] + pos_data["probabilities"]["Negative"],
            1.0,
            places=4,
        )

        neg_resp = self.client.post(
            "/predict",
            json={
                "text": "Worst movie ever. A total waste of time with horrible acting and a boring plot.",
                "model": "tfidf_logreg",
            },
        )
        self.assertEqual(neg_resp.status_code, 200)
        neg_data = neg_resp.json()
        self.assertEqual(neg_data["sentiment"], "Negative")
        self.assertGreater(neg_data["confidence"], 0.5)

    def test_predict_all_six_available_models_and_clean_metadata(self) -> None:
        pos_text = "This movie was absolutely wonderful! The story was engaging and the acting was superb."
        neg_text = "Worst movie ever. A total waste of time with horrible acting and a boring plot."

        for mkey, exp_flag in (
            ("tfidf_logreg", False),
            ("distilbert", False),
            ("bert", True),
            ("roberta", False),
            ("albert", False),
            ("electra", False),
            ("minilm", False),
            ("distilbert_lora", False),
        ):
            pos_resp = self.client.post("/predict", json={"text": pos_text, "model": mkey})
            self.assertEqual(pos_resp.status_code, 200, msg=f"Failed positive predict for {mkey}")
            pos_data = pos_resp.json()
            self.assertEqual(pos_data["sentiment"], "Positive", msg=mkey)
            self.assertGreater(pos_data["confidence"], 0.5, msg=mkey)
            self.assertEqual(pos_data["model"], mkey)
            self.assertEqual(pos_data["experimental"], exp_flag, msg=mkey)
            self.assertIsNone(pos_data["warning"], msg=mkey)
            self.assertAlmostEqual(
                pos_data["probabilities"]["Positive"] + pos_data["probabilities"]["Negative"],
                1.0,
                places=4,
            )

            neg_resp = self.client.post("/predict", json={"text": neg_text, "model": mkey})
            self.assertEqual(neg_resp.status_code, 200, msg=f"Failed negative predict for {mkey}")
            neg_data = neg_resp.json()
            self.assertEqual(neg_data["sentiment"], "Negative", msg=mkey)
            self.assertGreater(neg_data["confidence"], 0.5, msg=mkey)
            self.assertIsNone(neg_data["warning"], msg=mkey)

    def test_predict_invalid_and_unavailable_model_names(self) -> None:
        for bad_model in ("deberta", "nonexistent"):
            resp = self.client.post(
                "/predict",
                json={"text": "Nice film.", "model": bad_model},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("application/json", resp.headers.get("content-type", ""))
            data = resp.json()
            self.assertEqual(data["error"], "model_not_available")
            self.assertEqual(
                data["available_models"],
                ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "minilm", "distilbert_lora"],
            )

        empty_model_resp = self.client.post(
            "/predict",
            json={"text": "Nice film.", "model": "   "},
        )
        self.assertEqual(empty_model_resp.status_code, 422)
        self.assertIn("application/json", empty_model_resp.headers.get("content-type", ""))
        self.assertEqual(empty_model_resp.json()["error"], "validation_error")

    def test_predict_empty_whitespace_and_html_only_input(self) -> None:
        for bad_text in ("", "   \n\t  ", "<br /> <br/>"):
            resp = self.client.post(
                "/predict",
                json={"text": bad_text, "model": "tfidf_logreg"},
            )
            self.assertEqual(resp.status_code, 422)
            self.assertIn("application/json", resp.headers.get("content-type", ""))
            data = resp.json()
            self.assertEqual(data["error"], "validation_error")
            self.assertTrue(data["message"])

    def test_errors_always_return_json(self) -> None:
        not_found = self.client.get("/does-not-exist")
        self.assertEqual(not_found.status_code, 404)
        self.assertIn("application/json", not_found.headers.get("content-type", ""))
        self.assertEqual(not_found.json()["error"], "http_error")

        bad_json = self.client.post(
            "/predict",
            content="{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json.status_code, 422)
        self.assertIn("application/json", bad_json.headers.get("content-type", ""))
        self.assertEqual(bad_json.json()["error"], "validation_error")

    def test_sslkeylogfile_sanitization(self) -> None:
        prev = os.environ.get("SSLKEYLOGFILE")
        try:
            os.environ["SSLKEYLOGFILE"] = r"\\.\aswMonFltProxy\0249611ef25b022d"
            if os.name == "nt":
                self.assertTrue(sanitize_windows_sslkeylogfile())
                self.assertNotIn("SSLKEYLOGFILE", os.environ)
        finally:
            if prev is None:
                os.environ.pop("SSLKEYLOGFILE", None)
            else:
                os.environ["SSLKEYLOGFILE"] = prev

    def test_incomplete_model_directory_not_exposed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            (tmp_models / "distilbert").mkdir(parents=True)
            (tmp_models / "distilbert" / "config.json").write_text("{}", encoding="utf-8")
            (tmp_models / "roberta").mkdir(parents=True)
            tmp_results.mkdir(parents=True)

            isolated_app = create_app(ModelManager(models_dir=tmp_models, results_dir=tmp_results))
            with TestClient(isolated_app) as isolated_client:
                health = isolated_client.get("/health").json()
                self.assertEqual(health["status"], "degraded")
                self.assertEqual(health["models_loaded"], 0)
                self.assertEqual(health["available_models"], [])
                models = isolated_client.get("/models").json()
                self.assertEqual(models["count"], 0)

    def test_corrupted_model_excluded_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            (tmp_models / "roberta").mkdir(parents=True)
            (tmp_models / "roberta" / "config.json").write_text('{"model_type": "roberta"}', encoding="utf-8")
            (tmp_models / "roberta" / "model.safetensors").write_bytes(b"corrupted-not-safetensors")
            (tmp_models / "roberta" / "tokenizer.json").write_text("{}", encoding="utf-8")
            tmp_results.mkdir(parents=True)

            isolated_app = create_app(ModelManager(models_dir=tmp_models, results_dir=tmp_results))
            with TestClient(isolated_app) as isolated_client:
                health = isolated_client.get("/health").json()
                self.assertEqual(health["models_loaded"], 0)
                self.assertEqual(health["available_models"], [])

    def test_all_nine_models_exposed_when_verified(self) -> None:
        import json
        from unittest.mock import patch

        keys = ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta", "minilm", "distilbert_lora"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            tmp_results.mkdir(parents=True)
            for key in keys:
                mdir = tmp_models / key
                mdir.mkdir(parents=True)
                if key == "tfidf_logreg":
                    (mdir / "tfidf_vectorizer.joblib").write_bytes(b"stub")
                    (mdir / "logreg_model.joblib").write_bytes(b"stub")
                elif key == "distilbert_lora":
                    (mdir / "adapter_config.json").write_text('{"base_model_name_or_path": "distilbert"}', encoding="utf-8")
                    (mdir / "adapter_model.safetensors").write_bytes(b"stub")
                else:
                    (mdir / "config.json").write_text("{}", encoding="utf-8")
                    (mdir / "model.safetensors").write_bytes(b"stub")
                    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
                (tmp_results / f"{key}.json").write_text(
                    json.dumps(
                        {
                            "model_key": key,
                            "cpu_fallback_active": False,
                            "evaluation_scope": "Full fair test split",
                            "test_metrics": {"accuracy": 0.91, "precision": 0.91, "recall": 0.91, "f1": 0.91},
                        }
                    ),
                    encoding="utf-8",
                )

            mgr = ModelManager(models_dir=tmp_models, results_dir=tmp_results, max_cached_transformers=2)
            with patch.object(ModelManager, "_load_handle", return_value={"stub": True}):
                isolated_app = create_app(mgr)
                with TestClient(isolated_app) as isolated_client:
                    models_resp = isolated_client.get("/models").json()
                    self.assertEqual(models_resp["count"], 9)
                    returned_keys = [m["key"] for m in models_resp["models"]]
                    self.assertEqual(returned_keys, keys)
                    for m in models_resp["models"]:
                        self.assertFalse(m["experimental"])
                        self.assertTrue(m["fair_comparison"])
                        self.assertTrue(m["evaluated"])

    def test_real_peft_lora_adapter_loading_and_prediction(self) -> None:
        import shutil
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForSequenceClassification

        src_distil = Path(__file__).resolve().parent.parent / "models" / "distilbert"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            tmp_results.mkdir(parents=True)
            shutil.copytree(src_distil, tmp_models / "distilbert")
            base_m = AutoModelForSequenceClassification.from_pretrained(str(tmp_models / "distilbert"), local_files_only=True)
            peft_m = get_peft_model(
                base_m,
                LoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.1,
                    bias="none",
                    target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
                ),
            )
            peft_m.save_pretrained(str(tmp_models / "distilbert_lora"))

            mgr = ModelManager(models_dir=tmp_models, results_dir=tmp_results)
            isolated_app = create_app(mgr)
            with TestClient(isolated_app) as isolated_client:
                m_keys = [m["key"] for m in isolated_client.get("/models").json()["models"]]
                self.assertIn("distilbert_lora", m_keys)
                pred = isolated_client.post(
                    "/predict",
                    json={"text": "An amazing movie!", "model": "distilbert_lora"},
                )
                self.assertEqual(pred.status_code, 200)
                pdata = pred.json()
                self.assertEqual(pdata["model"], "distilbert_lora")
                self.assertIn(pdata["sentiment"], ("Positive", "Negative"))
                exp = isolated_client.post(
                    "/explain",
                    json={"text": "An amazing movie with great acting!", "model": "distilbert_lora", "num_features": 4, "num_samples": 16},
                )
                self.assertEqual(exp.status_code, 200)
                self.assertEqual(exp.json()["model"], "distilbert_lora")
                self.assertGreater(len(exp.json()["weights"]), 0)

    def test_lazy_lru_cache_eviction(self) -> None:
        import json
        from unittest.mock import patch

        keys = ["distilbert", "roberta", "albert"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_results = Path(tmpdir) / "results"
            tmp_results.mkdir(parents=True)
            for key in keys:
                mdir = tmp_models / key
                mdir.mkdir(parents=True)
                (mdir / "config.json").write_text("{}", encoding="utf-8")
                (mdir / "model.safetensors").write_bytes(b"stub")
                (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
                (tmp_results / f"{key}.json").write_text(
                    json.dumps({"model_key": key, "cpu_fallback_active": False, "test_metrics": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9}}),
                    encoding="utf-8",
                )

            mgr = ModelManager(models_dir=tmp_models, results_dir=tmp_results, max_cached_transformers=2, lazy_load=True)
            mgr.preload_available_models()
            self.assertEqual(mgr.loaded_in_memory_keys(), [])
            with patch.object(ModelManager, "_load_handle", side_effect=lambda k, t: {"k": k}):
                with patch.object(ModelManager, "_predict_proba_with_handle", return_value=__import__("numpy").array([[0.1, 0.9]])):
                    mgr.predict("great movie", "distilbert")
                    self.assertEqual(mgr.loaded_in_memory_keys(), ["distilbert"])
                    mgr.predict("great movie", "roberta")
                    self.assertEqual(mgr.loaded_in_memory_keys(), ["distilbert", "roberta"])
                    mgr.predict("great movie", "albert")
                    self.assertEqual(mgr.loaded_in_memory_keys(), ["roberta", "albert"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
