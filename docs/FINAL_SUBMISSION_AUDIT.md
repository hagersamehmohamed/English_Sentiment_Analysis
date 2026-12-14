# Final Submission Audit — English Sentiment Analysis (IMDB 50K)

**Audit Date:** 2026-12-14  
**Project Root:** `C:\Users\PC\Videos\project AI2\English_Sentiment_Analysis_backup_2026-12-06`  
**Pre-Edit Backup:** `C:\Users\PC\Videos\English_Sentiment_Analysis_backup_2026-12-14`  
**Python Environment:** `.venv` (`Python 3.12.16 AMD64`, `torch==2.15.0+cpu`, `cuda: False`, `transformers==5.27.0`, `sentencepiece==0.2.3`, `protobuf==7.36.2`, `tiktoken==0.14.0`, `fastapi==0.165.2`, `gradio==6.33.0`, `scikit-learn==1.9.1`, `lime==0.2.0.1`)

---

## 1. Status of All Seven Required Models

| # | Model ID | Display Name | Training Status | Evaluation Status | Local Checkpoint (`models/<id>/`) | Results JSON (`docs/results/<id>.json`) | Accuracy | Precision | Recall | F1-Score | Size (MB) | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | `tfidf_logreg` | TF-IDF + Logistic Regression (Baseline) | **Completed** (`19,921` train / `4,981` val) | **Fully Evaluated (24,676)** | Present (`logreg_model.joblib`, `tfidf_vectorizer.joblib`) | Verified | `0.8893` | `0.8907` | `0.8891` | `0.8899` | `2.56` | `50,001` |
| 1 | `distilbert` | DistilBERT (`distilbert-base-uncased`) | **Completed** (`3` epochs, `Tesla T4`) | **Fully Evaluated (24,676)** | Present (`model.safetensors`, `config.json`, tokenizer, `training_config.json`) | Verified (from `01_DistilBERT.ipynb` + local LIME verification) | `0.9154` | `0.9147` | `0.9174` | `0.9160` | `256.11` | `66,955,010` |
| 2 | `bert` | BERT-base (`bert-base-uncased`) | **Experimental (CPU Subset)** (`1` epoch, `use_cpu=True`) | **Not Evaluated (Full Test Split)** | Present (`model.safetensors`, `config.json`, tokenizer, `training_args.bin`) | Metadata JSON (`evaluation_status: "Experimental — CPU Subset"`) | `N/A` | `N/A` | `N/A` | `N/A` | `418.36` | `109,483,778` |
| 3 | `roberta` | RoBERTa-base (`roberta-base`) | **Completed** (`3` epochs, `Tesla T4`) | **Not Evaluated** (~196.7 min estimated on local CPU) | Present (`model.safetensors`, `config.json`, tokenizer, `training_config.json`) | Metadata JSON (`evaluation_status: "Evaluation Pending"`) | `N/A` | `N/A` | `N/A` | `N/A` | `478.92` | `124,647,170` |
| 4 | `albert` | ALBERT (`albert-base-v2`) | **Completed** (`3` epochs, `Tesla T4`) | **Not Evaluated** (~153.5 min estimated on local CPU) | Present (`model.safetensors`, `config.json`, tokenizer, `training_config.json`) | Metadata JSON (`evaluation_status: "Evaluation Pending"`) | `N/A` | `N/A` | `N/A` | `N/A` | `46.75` | `11,685,122` |
| 5 | `electra` | ELECTRA-small (`google/electra-small-discriminator`) | **Completed** (`3` epochs, `Tesla T4`) | **Fully Evaluated (24,676)** (executed locally on CPU in `1,272.86s`) | Present (`model.safetensors`, `config.json`, tokenizer, `training_config.json`) | Verified | `0.9060` | `0.8937` | `0.9230` | `0.9081` | `52.40` | `13,549,314` |
| 6 | `deberta` | DeBERTa-v3-small (`microsoft/deberta-v3-small`) | **Checkpoint Missing** | **Checkpoint Missing** | Missing (neither in `models/deberta/` nor any backup) | Not created (no fabricated results) | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |

---

## 2. Dataset Verification (`data/splits/`)

- Verified clean, non-overlapping splits (`SEED = 42`, total `49,578` deduplicated reviews):
  - `data/splits/train.csv`: `19,921` reviews (`9,945` Negative, `9,976` Positive)
  - `data/splits/val.csv`: `4,981` reviews (`2,486` Negative, `2,495` Positive)
  - `data/splits/test.csv`: `24,676` reviews (`12,265` Negative, `12,411` Positive)
- Confirmed exact full-test evaluation matrices on all `24,676` test reviews:
  - `tfidf_logreg`: `[[10911, 1354], [1377, 11034]]`
  - `distilbert`: `[[11203, 1062], [1025, 11386]]`
  - `electra`: `[[10902, 1363], [956, 11455]]`

---

## 3. Comparison Table & Chart Verification (`scripts/evaluate_comparison.py` & `scripts/evaluate_saved_models.py`)

- **Single Source of Truth:** `docs/results/*.json` -> `scripts/evaluate_comparison.py` -> `docs/model_comparison.csv`, `artifacts/model_comparison.csv`, `artifacts/model_comparison.json`, `artifacts/training_summary.md`, and `docs/figures/*.png`.
- **17 Required Columns Verified:** `Model`, `Model Type`, `Training Status`, `Evaluation Status`, `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Training Time (seconds)`, `Inference Time (ms/sample)`, `Inference Speed (samples/second)`, `Model Size (MB)`, `Total Parameters`, `Train Dataset Size`, `Validation Dataset Size`, `Test Dataset Size`, `Evaluation Date`. Missing fields display `N/A` cleanly (zero fake numbers).
- **8 Required Comparison Figures + Summary Verified (All 7 Models on X-Axis; Missing Metrics Drawn Transparently with `Not Eval` / `No Ckpt` Labels Instead of Fake Zero Bars):**
  - `docs/figures/model_accuracy_comparison.png`, `model_precision_comparison.png`, `model_recall_comparison.png`, `model_f1_comparison.png`, `model_training_time_comparison.png`, `model_inference_speed_comparison.png`, `model_size_comparison.png`, `model_parameters_comparison.png`, `model_comparison_summary.png`.

---

## 4. GUI Cleanup, Charts & LIME Fixes (`gui/app.py`, `gui/api_client.py`)

- Removed intrusive yellow/orange/red warning banners across **Home**, **Try the Model**, **Model Comparison**, **Evaluation**, and **Explainability** and set `warning=None` on successful `POST /predict` and `POST /explain` responses.
- Replaced repetitive banners with neutral status pills (`Fully Evaluated`, `Not Evaluated`, `Experimental (CPU Subset)`, `Checkpoint Missing`) plus hover tooltips.
- Fixed dropdown synchronization bugs:
  - Switching models in Home, Try the Model, or Explainability now updates the LIME plot and description for the selected model immediately instead of leaving TF-IDF or BERT charts behind.
  - `Evaluation` and `Explainability` offline reference dropdowns now initialize matching `best_key` (`DistilBERT`) and dynamically refresh when comparison results are updated.
- Increased `SentimentAPIClient` timeout from `60s` to `120s` so CPU-based live LIME runs on larger transformers do not spuriously time out.

---

## 5. FastAPI Backend Audit (`api/app.py`, `api/model_manager.py`, `api/schemas.py`)

- Unified 7-model catalog (`tfidf_logreg`, `distilbert`, `bert`, `roberta`, `albert`, `electra`, `deberta`) with lazy LRU memory caching (`max_cached_transformers=2`) and accurate separation between `available` (`6/7`) and `evaluated` (`3/7`).
- Normalized labels (`0 = Negative`, `1 = Positive`) and consistent JSON errors (`400 model_not_available`, `422 validation_error`).

---

## 6. Notebook Validation (`notebooks/00`–`06`)

- All 7 canonical notebooks (`00_Data_Preprocessing_Baseline.ipynb` through `06_DeBERTa.ipynb`) passed code-cell `ast.parse()` validation.
- Repaired `notebooks/06_DeBERTa.ipynb` verified cleanly for SentencePiece `spm.model` corruption detection/recovery, `tok_train`/`tok_val`/`tok_test` creation (`19,921 / 4,981 / 24,676`), `bf16`/`fp16` Tesla T4 configuration, and local save/reload.

---

## 7. Automated & Live Integration Test Results

- **Unit & Integration Suite:** `.\.venv\Scripts\python.exe -u -m unittest tests.test_api tests.test_gui_integration -v` — **23/23 passed** (`21.327s`).
- **Live Server Integration Verification (`uvicorn 127.0.0.1:18010` + `gradio 127.0.0.1:17870`):**
  - `GET /health` -> `200 OK`, `models_loaded=6`
  - `GET /models?include_unavailable=true` -> all 7 models with accurate availability and evaluation statuses
  - `POST /predict` -> Positive and Negative predictions verified across all **6 saved models** (`tfidf_logreg`, `distilbert`, `bert`, `roberta`, `albert`, `electra`), `warning=None`; `deberta` returned `400 model_not_available`; empty text returned `422 validation_error`
  - `POST /explain` -> Live LIME weights verified for `electra` and `roberta`
  - Live Gradio callbacks via `gradio_client` -> verified `Try the Model` (`distilbert` + live LIME), `Explainability` (`roberta` live LIME & `distilbert` offline LIME reference), `Model Comparison` (`Accuracy`, `Model Size (MB)`), `Evaluation` (`electra` 0.9060 / 24,676), and `Dashboard Status` (`3/7 Fully Evaluated`).
  - *Note on Chrome DevTools automation:* Direct Chrome DevTools connection could not attach (`DevToolsActivePort` absent because Chrome remote debugging was not active on the host), so live Gradio HTTP/UI callbacks were verified via `gradio_client`.

---

## 8. Remaining Hardware Limitations & Pending GPU Work

1. **`roberta` and `albert` full 24,676-sample test evaluation:** Both 3-epoch T4 checkpoints are loaded and verified for live prediction/LIME, but local CPU-only evaluation (`~153–197 min` each) exceeds interactive session limits. Run `scripts/evaluate_saved_models.py --models roberta albert` on a CUDA GPU runtime (or run `notebooks/03_RoBERTa.ipynb` / `notebooks/04_ALBERT.ipynb` eval cells in Colab) and copy `docs/results/roberta.json` & `docs/results/albert.json`.
2. **`bert` full 3-epoch GPU training:** Local `models/bert/` is an experimental 1-epoch CPU-subset checkpoint; run `notebooks/02_BERT.ipynb` on Colab T4 GPU to replace it with a full 3-epoch model.
3. **`deberta` Colab T4 training:** `models/deberta/` is absent locally and in all backups; run the repaired `notebooks/06_DeBERTa.ipynb` on Colab T4 GPU and copy `models/deberta/` and `docs/results/deberta.json` locally.
