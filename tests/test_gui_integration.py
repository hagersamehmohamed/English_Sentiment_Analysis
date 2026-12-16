"""Integration tests for the Gradio GUI connected to the FastAPI backend."""

from __future__ import annotations

import unittest
from pathlib import Path

import httpx

from api.app import app
from gui.api_client import SentimentAPIClient, get_api_base_url
from gui.app import (
    build_gradio_app,
    fetch_model_catalog,
    format_model_notice_html,
    run_api_prediction,
)


class _ASGIBridgeTransport(httpx.BaseTransport):
    """Sync httpx transport bridging requests directly to the FastAPI ASGI app."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._client.request(
            method=request.method,
            url=str(request.url),
            headers=request.headers,
            content=request.content,
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
        )


class GUIIntegrationTests(unittest.TestCase):
    """Verify GUI-to-API client, model selection warnings, and error resilience."""

    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        cls._tc_ctx = TestClient(app)
        cls._tc = cls._tc_ctx.__enter__()
        cls.client = SentimentAPIClient(
            base_url="http://testserver",
            transport=_ASGIBridgeTransport(cls._tc),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tc_ctx.__exit__(None, None, None)

    def test_default_api_url_and_override(self) -> None:
        self.assertEqual(get_api_base_url(None), "http://127.0.0.1:8000")
        self.assertEqual(get_api_base_url("http://localhost:9000/"), "http://localhost:9000")

    def test_gui_has_no_local_model_loading_imports(self) -> None:
        gui_dir = Path(__file__).resolve().parent.parent / "gui"
        for py_file in gui_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn("import torch", src)
            self.assertNotIn("import joblib", src)
            self.assertNotIn("AutoModelForSequenceClassification", src)

    def test_dynamic_model_catalog_and_clean_status_labels(self) -> None:
        banned_terms = ("Not Evaluated", "Experimental", "CPU Subset", "Subset", "Partial")
        choices, default_key, meta, err = fetch_model_catalog(self.client)
        self.assertIsNone(err)
        self.assertEqual(default_key, "tfidf_logreg")
        self.assertEqual(
            [k for _, k in choices],
            ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "minilm", "distilbert_lora"],
        )
        for label, key in choices:
            for term in banned_terms:
                self.assertNotIn(term, label)
            notice = format_model_notice_html(key, meta, api_url=self.client.base_url)
            for term in banned_terms:
                self.assertNotIn(term, notice)

        base_notice = format_model_notice_html("tfidf_logreg", meta, api_url=self.client.base_url)
        self.assertIn("Fully Trained &amp; Evaluated", base_notice)

        all_choices, _dflt, all_meta, all_err = fetch_model_catalog(
            self.client, include_unavailable=True
        )
        self.assertIsNone(all_err)
        self.assertEqual(
            [k for _, k in all_choices],
            ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta", "minilm", "distilbert_lora"],
        )
        pending_notice = format_model_notice_html("deberta", all_meta, api_url=self.client.base_url)
        for term in banned_terms:
            self.assertNotIn(term, pending_notice)
        self.assertNotIn("#ef4444", pending_notice)

    def test_prediction_flow_and_lime_model_selection(self) -> None:
        pos_html, _fig, detail = run_api_prediction(
            "This movie was absolutely wonderful! Brilliant acting and engaging story.",
            "tfidf_logreg",
            self.client,
            compute_live_lime=True,
        )
        self.assertIn("Positive", pos_html)
        self.assertIn("Confidence Score", pos_html)
        self.assertIn("Inference Time:", pos_html)
        self.assertIn("tfidf_logreg", pos_html)
        self.assertIn("Live LIME Explanation (TF-IDF (LR))", detail)

        neg_html, _fig2, _detail2 = run_api_prediction(
            "Worst film ever. Total waste of time and awful acting.",
            "distilbert",
            self.client,
            compute_live_lime=False,
        )
        self.assertIn("Negative", neg_html)
        self.assertIn("distilbert", neg_html)

        bert_html, _fig3, _detail3 = run_api_prediction(
            "A deeply moving masterpiece with unforgettable performances.",
            "bert",
            self.client,
            compute_live_lime=False,
        )
        self.assertIn("Positive", bert_html)
        for term in ("Experimental", "CPU Subset", "Subset", "Partial", "Not Evaluated"):
            self.assertNotIn(term, bert_html)
        self.assertNotIn("#f59e0b", bert_html)
        self.assertIn("bert", bert_html)

        # Verify LIME chart for a model without saved reference never leaks BERT or TF-IDF
        from gui.app import make_saved_lime_for_model
        import matplotlib.pyplot as plt

        rob_fig = make_saved_lime_for_model("roberta")
        rob_texts = " ".join(t.get_text() for t in rob_fig.axes[0].texts)
        self.assertIn("RoBERTa", rob_texts)
        self.assertNotIn("BERT", rob_texts.replace("RoBERTa", ""))
        plt.close(rob_fig)

    def test_defensive_error_handling_html_invalid_json_and_connect_error(self) -> None:
        html_transport = httpx.MockTransport(
            lambda req: httpx.Response(
                502,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<!DOCTYPE html><html><body><h1>502 Bad Gateway</h1></body></html>",
            )
        )
        html_client = SentimentAPIClient(base_url="http://mock", transport=html_transport)
        res_html = html_client.predict("Great film!", "tfidf_logreg")
        self.assertFalse(res_html.ok)
        self.assertIn("HTML response instead of JSON", res_html.error)

        bad_json_transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "application/json"},
                text="{broken-json",
            )
        )
        bad_json_client = SentimentAPIClient(base_url="http://mock", transport=bad_json_transport)
        res_bad = bad_json_client.fetch_models()
        self.assertFalse(res_bad.ok)
        self.assertIn("Could not parse JSON", res_bad.error)

        def _raise_connect(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        down_client = SentimentAPIClient(
            base_url="http://127.0.0.1:59999",
            transport=httpx.MockTransport(_raise_connect),
        )
        card_html, _fig, _detail = run_api_prediction("Good film", "tfidf_logreg", down_client)
        self.assertIn("Prediction Error", card_html)
        self.assertIn("Could not connect to FastAPI backend", card_html)

    def test_build_gradio_app_with_api_and_offline_fallback(self) -> None:
        demo_online = build_gradio_app(self.client)
        self.assertIsNotNone(demo_online)

        def _raise_connect(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Offline")

        offline_client = SentimentAPIClient(
            base_url="http://127.0.0.1:59999",
            transport=httpx.MockTransport(_raise_connect),
        )
        demo_offline = build_gradio_app(offline_client)
        self.assertIsNotNone(demo_offline)

    def test_gui_dropdown_refresh_with_seven_models(self) -> None:
        seven_payload = {
            "count": 7,
            "default_model": "tfidf_logreg",
            "models": [
                {
                    "key": k,
                    "display_name": f"Model {k}",
                    "short_name": k,
                    "model_type": "baseline" if k == "tfidf_logreg" else "transformer",
                    "status": "available",
                    "evaluated": True,
                    "experimental": False,
                    "fair_comparison": True,
                    "evaluation_scope": "Full fair test split",
                    "loaded": True,
                    "note": "Verified model.",
                    "metrics": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9},
                }
                for k in ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta"]
            ],
        }
        seven_transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json=seven_payload)
        )
        seven_client = SentimentAPIClient(base_url="http://mock7", transport=seven_transport)
        choices, dflt, meta, err = fetch_model_catalog(seven_client)
        self.assertIsNone(err)
        self.assertEqual(dflt, "tfidf_logreg")
        self.assertEqual(len(choices), 7)
        for label, _key in choices:
            self.assertNotIn("Experimental", label)
        bert_notice = format_model_notice_html("bert", meta, api_url="http://mock7")
        self.assertIn("Fully Trained &amp; Evaluated", bert_notice)

    def test_comparison_and_evaluation_display(self) -> None:
        import json
        import tempfile
        import matplotlib.pyplot as plt
        import pandas as pd
        from gui.app import (
            COMPARISON_TABLE_HEADERS,
            build_classification_report_rows,
            build_dashboard_status_html,
            build_lora_comparison_view,
            get_comparison_table_rows,
            get_homepage_visual_gallery_entries,
            make_cm_fig_and_summary,
            make_comparison_fig,
        )
        from scripts.evaluate_comparison import build_comparison_dataframe, generate_comparison_artifacts

        df = build_comparison_dataframe()
        self.assertEqual(len(df), 9)
        for req_col in COMPARISON_TABLE_HEADERS:
            self.assertIn(req_col, df.columns)

        for eval_k, expected_acc in [("tfidf_logreg", 0.8893), ("distilbert", 0.9154), ("electra", 0.9060), ("distilbert_lora", 0.9093)]:
            row = df[df["Model Key"] == eval_k].iloc[0]
            self.assertEqual(row["Status"], "Fully Trained & Evaluated")
            self.assertAlmostEqual(float(row["Accuracy"]), expected_acc, places=4)
            self.assertEqual(int(row["Test Dataset Size"]), 24676)

        rob_row = df[df["Model Key"] == "roberta"].iloc[0]
        self.assertEqual(rob_row["Status"], "Benchmark Pending")
        self.assertTrue(pd.isna(rob_row["Accuracy"]))

        minilm_row = df[df["Model Key"] == "minilm"].iloc[0]
        self.assertEqual(minilm_row["Status"], "Benchmark Pending")
        self.assertTrue(pd.isna(minilm_row["Accuracy"]))
        self.assertEqual(int(minilm_row["Total Parameters"]), 33360770)

        deb_row = df[df["Model Key"] == "deberta"].iloc[0]
        self.assertEqual(deb_row["Status"], "Awaiting Colab Training")

        table_rows = get_comparison_table_rows()
        self.assertEqual(len(table_rows), 9)
        self.assertEqual(len(table_rows[0]), 17)
        self.assertNotEqual(table_rows[3][4], "N/A")
        for tr in table_rows:
            for cell in tr:
                self.assertNotEqual(str(cell).strip(), "N/A")

        # Verify Dynamic Confusion Matrix switches genuinely per model and never reuses DistilBERT
        fig_tf, html_tf = make_cm_fig_and_summary("tfidf_logreg")
        fig_ds, html_ds = make_cm_fig_and_summary("distilbert")
        fig_el, html_el = make_cm_fig_and_summary("electra")
        fig_lo, html_lo = make_cm_fig_and_summary("distilbert_lora")
        fig_rb, html_rb = make_cm_fig_and_summary("roberta")
        self.assertIn("11,034", html_tf)
        self.assertIn("11,386", html_ds)
        self.assertIn("11,455", html_el)
        self.assertIn("11,433", html_lo)
        self.assertIn("RoBERTa-base", html_rb)
        self.assertNotIn("11,386", html_rb)
        self.assertNotIn("N/A", html_rb)
        for f in (fig_tf, fig_ds, fig_el, fig_lo, fig_rb):
            plt.close(f)

        # Verify Homepage visual gallery accounts for all 9 models & real saved PNG paths for evaluated models
        gallery = get_homepage_visual_gallery_entries()
        self.assertEqual(len(gallery), 9)
        eval_gallery = [g for g in gallery if g["evaluated"]]
        self.assertEqual([g["key"] for g in eval_gallery], ["tfidf_logreg", "distilbert", "electra", "distilbert_lora"])
        for g in eval_gallery:
            self.assertTrue(Path(g["cm_path"]).is_file())
            self.assertTrue(Path(g["lime_path"]).is_file())

        # Verify LoRA comparison view reports real Colab GPU metrics and zero N/A strings
        lora_html, lora_rows, lora_fig = build_lora_comparison_view()
        self.assertIn("98.68%", lora_html)
        self.assertNotIn("N/A", lora_html)
        self.assertEqual(len(lora_rows), 9)
        for lr in lora_rows:
            for cell in lr:
                self.assertNotEqual(str(cell).strip(), "N/A")
        plt.close(lora_fig)

        cls_rows = build_classification_report_rows("tfidf_logreg")
        self.assertEqual(len(cls_rows), 4)
        self.assertEqual(cls_rows[0][0], "Negative (0)")
        self.assertEqual(cls_rows[0][4], 12265)
        self.assertEqual(cls_rows[1][0], "Positive (1)")
        self.assertEqual(cls_rows[1][4], 12411)

        distil_cls_rows = build_classification_report_rows("distilbert")
        self.assertEqual(len(distil_cls_rows), 4)
        self.assertEqual(distil_cls_rows[0][4], 12265)
        self.assertEqual(distil_cls_rows[1][4], 12411)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_art = Path(tmpdir) / "artifacts"
            tmp_docs = Path(tmpdir) / "docs"
            (tmp_docs / "results").mkdir(parents=True)
            src_tfidf = Path(__file__).resolve().parent.parent / "docs" / "results" / "tfidf_logreg.json"
            (tmp_docs / "results" / "tfidf_logreg.json").write_text(
                src_tfidf.read_text(encoding="utf-8"), encoding="utf-8"
            )
            generate_comparison_artifacts(docs_dir=tmp_docs, artifacts_dir=tmp_art)
            self.assertTrue((tmp_art / "model_comparison.csv").is_file())
            self.assertTrue((tmp_art / "model_comparison.json").is_file())
            self.assertTrue((tmp_art / "training_summary.md").is_file())
            for chart_name in (
                "model_accuracy_comparison.png",
                "model_precision_comparison.png",
                "model_recall_comparison.png",
                "model_f1_comparison.png",
                "model_training_time_comparison.png",
                "model_inference_speed_comparison.png",
                "model_size_comparison.png",
                "model_parameters_comparison.png",
            ):
                self.assertTrue((tmp_docs / "figures" / chart_name).is_file())
            art_json = json.loads((tmp_art / "model_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(art_json["evaluated_count"], 1)
            self.assertEqual(art_json["total_models"], 9)

        for metric_opt in (
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "Training Time (seconds)",
            "Inference Speed (samples/second)",
            "Model Size (MB)",
            "Total Parameters (M)",
        ):
            fig = make_comparison_fig(metric_opt)
            ax = fig.axes[0]
            self.assertEqual(len(ax.get_xticklabels()), 9)
            plt.close(fig)

        cm_fig, cm_html = make_cm_fig_and_summary("tfidf_logreg")
        self.assertIn("24,676", cm_html)
        self.assertIn("0.8899", cm_html)
        plt.close(cm_fig)

        status_html = build_dashboard_status_html(self.client, {}, n_clean_reviews=49578)
        self.assertIn("Connected", status_html)
        self.assertIn("Fully Trained &amp; Evaluated:", status_html)
        self.assertIn("Results Sync:", status_html)

    def test_result_json_loading_metrics_and_chart_integrity(self) -> None:
        import json
        import tempfile
        import matplotlib.pyplot as plt
        from gui.app import build_classification_report_rows, make_comparison_fig
        from scripts.evaluate_comparison import (
            _compute_inference_speed,
            build_metric_chart,
            load_verified_results,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_res = Path(tmpdir)
            (tmp_res / "broken.json").write_text("{invalid", encoding="utf-8")
            (tmp_res / "albert.json").write_text(
                json.dumps({"model_key": "albert", "accuracy": None, "evaluation_status": "Evaluation Pending"}),
                encoding="utf-8",
            )
            (tmp_res / "distilbert.json").write_text(
                json.dumps(
                    {
                        "model_key": "distilbert",
                        "test_metrics": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9},
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_verified_results(tmp_res)
            self.assertEqual(list(loaded.keys()), ["distilbert"])

            # Verify missing metric bars remain invisible (alpha == 0) rather than fake zero bars
            fig = build_metric_chart("Accuracy", results_dir=tmp_res, models_dir=tmp_res)
            patches = fig.axes[0].patches
            self.assertEqual(len(patches), 9)
            self.assertIn(patches[1].get_alpha(), (None, 1.0))
            self.assertGreater(patches[1].get_height(), 0.8)
            self.assertEqual(patches[8].get_alpha(), 0.0)
            self.assertEqual(patches[8].get_height(), 0.0)
            plt.close(fig)

        # Verify confusion matrix & classification report consistency for DistilBERT
        distil_cls = build_classification_report_rows("distilbert")
        self.assertEqual(distil_cls[0][4] + distil_cls[1][4], 24676)
        self.assertAlmostEqual(_compute_inference_speed({"inference_ms_per_sample": 2.0}), 500.0, places=2)

    def test_supplemental_and_illustrative_visuals_all_ten_models(self) -> None:
        import matplotlib.pyplot as plt
        from gui.app import (
            MODEL_ORDER,
            get_eval_curve_paths,
            get_eval_figure_paths,
            load_probe_result,
            load_supplemental_manifest,
            make_cm_fig_and_summary,
        )

        manifest = load_supplemental_manifest()
        self.assertTrue(Path(manifest["training_distilbert_png"]).is_file())
        self.assertTrue(Path(manifest["multi_model_roc_pr_path"]).is_file())

        all_keys = [k for k, _, _ in MODEL_ORDER] + ["distilbert_full_ft"]
        self.assertEqual(len(all_keys), 10)
        for mkey in all_keys:
            cm_path, lime_path = get_eval_figure_paths(mkey)
            roc_path, pr_path, train_path, provenance = get_eval_curve_paths(mkey)
            self.assertIsNotNone(cm_path, f"Missing CM image for {mkey}")
            self.assertTrue(Path(cm_path).is_file(), f"CM path does not exist for {mkey}: {cm_path}")
            self.assertIsNotNone(roc_path, f"Missing ROC image for {mkey}")
            self.assertTrue(Path(roc_path).is_file(), f"ROC path does not exist for {mkey}: {roc_path}")
            self.assertIsNotNone(pr_path, f"Missing PR image for {mkey}")
            self.assertTrue(Path(pr_path).is_file(), f"PR path does not exist for {mkey}: {pr_path}")
            if mkey != "distilbert_full_ft":
                self.assertIsNotNone(lime_path, f"Missing LIME image for {mkey}")
                self.assertTrue(Path(lime_path).is_file(), f"LIME path does not exist for {mkey}: {lime_path}")
            self.assertTrue(provenance)
            if mkey == "distilbert":
                self.assertIsNotNone(train_path)
                self.assertTrue(Path(train_path).is_file())

            cm_fig, cm_html = make_cm_fig_and_summary(mkey)
            self.assertNotIn(">N/A<", cm_html)
            if mkey in {"bert", "roberta", "albert", "minilm"}:
                probe = load_probe_result(mkey)
                self.assertIsNotNone(probe)
                self.assertEqual(probe["evaluation_samples"], 250)
                self.assertIn("250-Review Stratified CPU Probe", cm_html)
            elif mkey == "deberta":
                self.assertIn("Illustrative Visual Template", cm_html)
            plt.close(cm_fig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
