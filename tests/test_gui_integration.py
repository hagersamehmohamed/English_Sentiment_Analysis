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

    def test_dynamic_model_catalog_and_bert_selection_warning(self) -> None:
        choices, default_key, meta, err = fetch_model_catalog(self.client)
        self.assertIsNone(err)
        self.assertEqual(default_key, "tfidf_logreg")
        self.assertEqual([k for _, k in choices], ["tfidf_logreg", "bert"])

        bert_label = next(lbl for lbl, k in choices if k == "bert")
        self.assertIn("Experimental", bert_label)

        bert_notice = format_model_notice_html("bert", meta, api_url=self.client.base_url)
        self.assertIn("Experimental Model Selected", bert_notice)

        base_notice = format_model_notice_html("tfidf_logreg", meta, api_url=self.client.base_url)
        self.assertIn("Verified Model", base_notice)

        all_choices, _dflt, all_meta, all_err = fetch_model_catalog(
            self.client, include_unavailable=True
        )
        self.assertIsNone(all_err)
        self.assertEqual(
            [k for _, k in all_choices],
            ["tfidf_logreg", "distilbert", "bert", "roberta", "albert", "electra", "deberta"],
        )
        missing_notice = format_model_notice_html("roberta", all_meta, api_url=self.client.base_url)
        self.assertIn("Checkpoint Missing", missing_notice)

    def test_prediction_flow_for_tfidf_and_bert(self) -> None:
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
        self.assertNotIn("Experimental Warning", pos_html)
        self.assertIn("Live LIME Explanation", detail)

        neg_html, _fig2, _detail2 = run_api_prediction(
            "Worst film ever. Total waste of time and awful acting.",
            "tfidf_logreg",
            self.client,
            compute_live_lime=False,
        )
        self.assertIn("Negative", neg_html)
        self.assertIn("Inference Time:", neg_html)

        bert_html, _fig3, _detail3 = run_api_prediction(
            "A deeply moving masterpiece with unforgettable performances.",
            "bert",
            self.client,
            compute_live_lime=False,
        )
        self.assertIn("Positive", bert_html)
        self.assertIn("Experimental Warning", bert_html)
        self.assertIn("bert", bert_html)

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
        self.assertIn("Verified Model", bert_notice)

    def test_comparison_and_evaluation_display(self) -> None:
        import json
        import tempfile
        import matplotlib.pyplot as plt
        from gui.app import (
            COMPARISON_TABLE_HEADERS,
            build_classification_report_rows,
            build_dashboard_status_html,
            get_comparison_table_rows,
            make_cm_fig_and_summary,
            make_comparison_fig,
        )
        from scripts.evaluate_comparison import build_comparison_dataframe, generate_comparison_artifacts

        df = build_comparison_dataframe()
        self.assertEqual(len(df), 7)
        for req_col in COMPARISON_TABLE_HEADERS:
            self.assertIn(req_col, df.columns)

        tfidf_row = df[df["Model Key"] == "tfidf_logreg"].iloc[0]
        self.assertEqual(tfidf_row["Status"], "Executed")
        self.assertAlmostEqual(float(tfidf_row["Accuracy"]), 0.8893, places=4)
        self.assertEqual(int(tfidf_row["Train Dataset Size"]), 19921)
        self.assertEqual(int(tfidf_row["Validation Dataset Size"]), 4981)
        self.assertEqual(int(tfidf_row["Test Dataset Size"]), 24676)
        pending_rows = df[df["Model Key"] != "tfidf_logreg"]
        self.assertTrue(pending_rows["Accuracy"].isna().all())

        table_rows = get_comparison_table_rows()
        self.assertEqual(len(table_rows), 7)
        self.assertEqual(len(table_rows[0]), 17)
        self.assertEqual(table_rows[1][4], "N/A")

        cls_rows = build_classification_report_rows("tfidf_logreg")
        self.assertEqual(len(cls_rows), 4)
        self.assertEqual(cls_rows[0][0], "Negative (0)")
        self.assertEqual(cls_rows[0][4], 12265)
        self.assertEqual(cls_rows[1][0], "Positive (1)")
        self.assertEqual(cls_rows[1][4], 12411)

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
            self.assertEqual(art_json["total_models"], 7)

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
            self.assertEqual(len(ax.get_xticklabels()), 7)
            plt.close(fig)

        cm_fig, cm_html = make_cm_fig_and_summary("tfidf_logreg")
        self.assertIn("Evaluation Scope:", cm_html)
        self.assertIn("24,676", cm_html)
        self.assertIn("0.8899", cm_html)
        plt.close(cm_fig)

        status_html = build_dashboard_status_html(self.client, {}, n_clean_reviews=49578)
        self.assertIn("Connected", status_html)
        self.assertIn("Fully Evaluated:", status_html)
        self.assertIn("Results Sync:", status_html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
