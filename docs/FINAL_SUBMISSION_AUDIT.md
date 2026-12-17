# Final Submission Audit — English Sentiment Analysis (IMDB 50K)

**Audit Date:** 2026-12-17  
**Project Root:** `C:\Users\PC\Videos\project AI2\English_Sentiment_Analysis_backup_2026-12-06`  
**Pre-Audit Backup:** `backups\pre_audit_2026-12-17` (excluded from Git via `.gitignore`)  
**Python Environment:** `.venv` (`Python 3.12.16 AMD64`, `torch==2.15.0+cpu`, `cuda: False`, `transformers==5.27.0`, `peft==0.22.0`, `fastapi==0.165.2`, `gradio==6.33.0`, `scikit-learn==1.9.1`, `lime==0.2.0.1`)

---

## 1. Status of All Nine Configured Models

Six of the nine models have **completed full 24,676-review test-set evaluation**. Two models (`bert` pre-benchmark checkpoint and `minilm` 3-epoch T4 checkpoint) have saved weights locally and 250-review stratified CPU probes in `artifacts/supplemental_eval/`, while remaining pending full 24,676-review GPU/CPU benchmark evaluation. One model (`deberta`) has no saved weights locally and remains awaiting Colab T4 GPU training.

| # | Model Key | Display Name | Training Status | Evaluation Status (`24,676` Test Split) | Live API / GUI Inference | Saved Figures (`docs/figures/`) | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | `tfidf_logreg` | TF-IDF + Logistic Regression (Baseline) | Completed (Full Train Split) | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_tfidf_logreg.png`, `lime_baseline_examples.png` | `0.8893` | `0.8907` | `0.8891` | `0.8899` |
| 1 | `distilbert` | DistilBERT (`distilbert-base-uncased`) | Completed (3 Epochs, Tesla T4) | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_distilbert.png`, `lime_distilbert_examples.png` | `0.9154` | `0.9147` | `0.9174` | `0.9160` |
| 2 | `bert` | BERT-base (`bert-base-uncased`) | Pre-Benchmark Checkpoint (`1`-epoch CPU subset) | Awaiting Full GPU Run (`02_BERT.ipynb`) | Yes (+ Live LIME) | 250-review probe in `artifacts/supplemental_eval/` | `N/A` | `N/A` | `N/A` | `N/A` |
| 3 | `roberta` | RoBERTa-base (`roberta-base`) | Completed (3 Epochs, Tesla T4) | **Fully Trained & Evaluated** *(CPU eval)* | Yes (+ LIME) | `cm_roberta.png`, `lime_roberta_examples.png` | `0.9387` | `0.9358` | `0.9428` | `0.9393` |
| 4 | `albert` | ALBERT-base-v2 (`albert-base-v2`) | Completed (3 Epochs, Tesla T4) | **Fully Trained & Evaluated** *(CPU eval)* | Yes (+ LIME) | `cm_albert.png`, `lime_albert_examples.png` | `0.9260` | `0.9208` | `0.9332` | `0.9270` |
| 5 | `electra` | ELECTRA-small (`google/electra-small-discriminator`) | Completed (3 Epochs, Tesla T4) | **Fully Trained & Evaluated** *(CPU eval)* | Yes (+ LIME) | `cm_electra.png`, `lime_electra_examples.png` | `0.9060` | `0.8937` | `0.9230` | `0.9081` |
| 6 | `deberta` | DeBERTa-v3-small (`microsoft/deberta-v3-small`) | Awaiting Colab GPU | Awaiting Colab GPU (`06_DeBERTa.ipynb`) | `400 model_not_available` until weights added | Illustrative templates in `artifacts/illustrative_visuals/` | `N/A` | `N/A` | `N/A` | `N/A` |
| 7 | `minilm` | MiniLM-L12 (`microsoft/MiniLM-L12-H384-uncased`) | Completed (3 Epochs, Tesla T4) | Benchmark Pending (`24,676`-sample eval pending) | Yes (+ Live LIME) | 250-review probe in `artifacts/supplemental_eval/` | `N/A` | `N/A` | `N/A` | `N/A` |
| 8 | `distilbert_lora` | DistilBERT LoRA (`PEFT Adapter`) | Completed (3 Epochs, Tesla T4) | **Fully Trained & Evaluated** | Yes (+ LIME) | `cm_distilbert_lora.png`, `lime_distilbert_lora_examples.png` | `0.9093` | `0.9007` | `0.9212` | `0.9109` |

---

## 2. Audit Repairs & Verified Consistency

- **Training vs. Evaluation Status Integrity (`scripts/evaluate_comparison.py`):** Fixed `build_comparison_dataframe()` so transformer models trained for 3 epochs on Tesla T4 and later evaluated on CPU (`roberta`, `albert`, `electra`, plus `distilbert` and `distilbert_lora`) preserve `Completed (3 Epochs, Tesla T4)` as `Training Status` while showing `Tesla T4 train / CPU eval` in `Device` and `Fully Trained & Evaluated` in `Evaluation Status`. Synchronized `docs/model_comparison.csv`, `artifacts/model_comparison.csv`, `artifacts/model_comparison.json`, `artifacts/training_summary.md`, and the 8 comparison PNG charts in `docs/figures/`.
- **Improved Baseline Notebook (`notebooks/00_Baseline_TFIDF_LogReg.ipynb`):** Created and executed a clean 19-cell Baseline notebook matching the transformer notebook organization and dark cinematic plotting style, preserving `notebooks/00_Data_Preprocessing_Baseline.ipynb` untouched. Verifies the saved `models/tfidf_logreg/` checkpoint against `docs/results/tfidf_logreg.json` on all `24,676` test reviews without retraining.
- **GUI & Supplemental Visuals (`gui/app.py`, `scripts/generate_supplemental_visuals.py`):** Updated `get_homepage_visual_gallery_entries()` to pass `roc_path`, `pr_path`, `training_curve_path`, `auroc`, `is_probe`, and `is_illustrative` cleanly; fixed the DistilBERT Full FT confusion matrix path in the **LoRA vs Full FT** tab (`artifacts/supplemental_eval/figures/cm_distilbert_full_ft.png`); removed a stale hardcoded accuracy fallback string; and updated `scripts/generate_supplemental_visuals.py` to dynamically include `roberta` and `albert` among the fully evaluated transformers.
- **API Metadata Resolution (`api/model_manager.py`):** Updated `_inspect_training_metadata()` to use `_resolve_model_dir(key)` for consistent adapter path handling.

---

## 3. Executed Tests & Verification Summary

- **Evaluation & Notebook Audit Suite (`tests/test_evaluation_audit.py`):** Verifies `data/splits/test.csv` (`24,676` rows: `12,265` Neg, `12,411` Pos), zero `NaN`/`Inf` values, mathematical consistency of all confusion matrices and classification reports across all 6 evaluated models, synchronization across CSV/JSON/Markdown comparison artifacts, and JSON/AST validity across all 10 notebooks under `notebooks/`.
- **FastAPI & GUI Integration Suites (`tests/test_api.py`, `tests/test_gui_integration.py`):** Updated assertions for the 6 evaluated models (`tfidf_logreg`, `distilbert`, `roberta`, `albert`, `electra`, `distilbert_lora`) and verified `/health`, `/models`, `/predict`, `/explain`, LIME isolation, error handling, and gallery/chart rendering.
