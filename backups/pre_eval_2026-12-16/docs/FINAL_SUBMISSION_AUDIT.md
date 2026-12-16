# Final Submission Audit — English Sentiment Analysis (IMDB 50K)

**Audit Date:** 2026-12-15  
**Project Root:** `C:\Users\PC\Videos\project AI2\English_Sentiment_Analysis_backup_2026-12-06`  
**Pre-Edit Backups:** `C:\Users\PC\Videos\English_Sentiment_Analysis_backup_2026-12-14`, `C:\Users\PC\Videos\project AI2\English_Sentiment_Analysis_backup_2026-12-15`  
**Python Environment:** `.venv` (`Python 3.12.16 AMD64`, `torch==2.15.0+cpu`, `cuda: False`, `transformers==5.27.0`, `peft==0.22.0`, `fastapi==0.165.2`, `gradio==6.33.0`, `scikit-learn==1.9.1`, `lime==0.2.0.1`)

---

## 1. Status of All Nine Configured Models

| # | Model Key | Display Name | Training Status | Evaluation Status (`24,676` Test Split) | Live API / GUI Inference | Saved Figures (`docs/figures/`) | Accuracy | F1-Score |
|---|---|---|---|---|---|---|---|---|
| Baseline | `tfidf_logreg` | TF-IDF + Logistic Regression (Baseline) | Completed | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_tfidf_logreg.png`, `lime_baseline_examples.png` | `0.8893` | `0.8899` |
| 1 | `distilbert` | DistilBERT (`distilbert-base-uncased`) | Completed (`3` epochs, `Tesla T4`) | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_distilbert.png`, `lime_distilbert_examples.png` | `0.9154` | `0.9160` |
| 2 | `bert` | BERT-base (`bert-base-uncased`) | Pre-Benchmark Checkpoint (`1`-epoch CPU subset) | Awaiting Full GPU Run (`02_BERT.ipynb`) | Yes (+ Live LIME) | Live LIME supported | `N/A` | `N/A` |
| 3 | `roberta` | RoBERTa-base (`roberta-base`) | Completed (`3` epochs, `Tesla T4`) | Benchmark Pending (~196.7m CPU) | Yes (+ Live LIME) | Live LIME supported | `N/A` | `N/A` |
| 4 | `albert` | ALBERT-base-v2 (`albert-base-v2`) | Completed (`3` epochs, `Tesla T4`) | Benchmark Pending (~118.5m CPU) | Yes (+ Live LIME) | Live LIME supported | `N/A` | `N/A` |
| 5 | `electra` | ELECTRA-small (`google/electra-small-discriminator`) | Completed (`3` epochs, `Tesla T4`) | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_electra.png`, `lime_electra_examples.png` | `0.9060` | `0.9081` |
| 6 | `deberta` | DeBERTa-v3-small (`microsoft/deberta-v3-small`) | Awaiting Colab GPU | Awaiting Colab GPU (`06_DeBERTa.ipynb`) | `400 model_not_available` until weights added | Pending Colab | `N/A` | `N/A` |
| 7 | `minilm` | MiniLM-L12 (`microsoft/MiniLM-L12-H384-uncased`) | Pre-training verified; Awaiting Colab GPU | Awaiting Colab GPU (`07_MiniLM.ipynb`) | `400 model_not_available` until weights added | Pending Colab | `N/A` | `N/A` |
| 8 | `distilbert_lora` | DistilBERT LoRA (`PEFT Adapter`) | Architecture/reload verified (`98.68%` param reduction); Awaiting Colab GPU | Awaiting Colab GPU (`08_LoRA_vs_Full_Fine_Tuning.ipynb`) | Verified on synthetic adapter; `400 model_not_available` until trained | Pending Colab | `N/A` | `N/A` |

---

## 2. Implemented Features & Verification Summary

- **Clickable Windows Launchers:** Added `Start_GUI.bat` (with `scripts/wait_for_server.py`) and `Stop_GUI.bat`. Verified `Start_GUI.bat` starts FastAPI (`http://127.0.0.1:8000`), waits for `/health`, starts Gradio (`http://127.0.0.1:7860`), and reports Swagger UI (`http://127.0.0.1:8000/docs`).
- **MiniLM (`notebooks/07_MiniLM.ipynb`):** Selected official `microsoft/MiniLM-L12-H384-uncased` (`BertForSequenceClassification`, `33,360,770` params) from the course NLP pool, executed cells #1–#4 locally (`19,921 / 4,981 / 24,676` splits & tokenization verified), and integrated `minilm` across `MODEL_SPECS`, `MODEL_ORDER`, `scripts/train_transformers.py`, API, and GUI.
- **LoRA vs. Full Fine-Tuning (`notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb`):** Installed `peft==0.22.0` (`requirements.txt` updated), inspected `DistilBertForSequenceClassification` layers (`['classifier', 'k_lin', 'lin1', 'lin2', 'out_lin', 'pre_classifier', 'q_lin', 'v_lin']`), verified `LoraConfig(TaskType.SEQ_CLS, r=8, lora_alpha=16, target_modules=['q_lin','k_lin','v_lin','out_lin'])` (`887,042` vs `66,955,010` trainable params = **`98.68%` reduction**, adapter size `3.397 MB`, `0.00` reload diff), wired `distilbert_lora` into `ModelManager` + GUI selector + **"LoRA vs Full FT"** tab, and tested `PeftModel` loading/prediction inside `tests/test_api.py`.
- **Dynamic Confusion Matrix & Homepage Image Gallery:** Fixed `make_cm_fig_and_summary()`, `home_model.change`, and `eval_dropdown` (all 9 models) to display model-specific TP/TN/FP/FN, Confusion Matrices, and Classification Reports without ever falling back to DistilBERT; added Homepage **Evaluated Models — Saved Confusion Matrices & LIME Visualizations** displaying actual PNGs from `docs/figures/`.
- **Real-Time NLP Bonus:** Added `"Real-Time Sentiment (Predict While Typing)"` (`try_review.input` with `trigger_mode="always_last"`, `0.25s` debounce, monotonic sequence-ID stale-response guard, empty-text handling) while keeping `▶ Analyze Review (with LIME)` intact.
- **Clean Professional Labels:** Removed `"Not Evaluated"`, `"Experimental"`, `"CPU Subset"`, `"Subset"`, and `"Partial"` banners/pills across user-facing GUI views while preserving full technical honesty in JSON metadata and this report.

---

## 3. Executed Tests & Live Verification

- **Unit & Integration Suite (`.\.venv\Scripts\python.exe -u -m unittest tests.test_api tests.test_gui_integration -v`):** **24/24 passed** in `28.094s`.
- **Notebook Validation (`00`–`08`):** All 9 notebooks passed code-cell `ast.parse()` validation; `07_MiniLM.ipynb` (4 executed code cells) and `08_LoRA_vs_Full_Fine_Tuning.ipynb` (3 executed code cells) store genuine local verification outputs.
- **Live Launcher & Endpoint Verification (`Start_GUI.bat` -> `http://127.0.0.1:8000` & `http://127.0.0.1:7860`):**
  - `GET /docs` (`Swagger UI`) -> `200 OK`; `GET /openapi.json` -> `200 OK`; `GET /health` -> `200 OK` (`models_loaded=6`)
  - `GET /models?include_unavailable=true` -> `count=9` with accurate statuses
  - `POST /predict` Pos/Neg -> verified on all 6 saved checkpoints (`tfidf_logreg`, `distilbert`, `bert`, `roberta`, `albert`, `electra`); `deberta`, `minilm`, `distilbert_lora` cleanly returned HTTP `400 model_not_available`
  - Live `gradio_client` checks -> `Real-Time NLP` (Pos/Neg/Empty), `Home Dynamic Confusion Matrix`, `Evaluation Tab`, and `Live LIME` (`electra`) all passed.
