# English Sentiment Analysis (IMDB 50K Movie Reviews)

**Course:** Basic of AI Skills — NLP Track (Classification #7: English Sentiment Analysis)  
**Task:** Binary Text Classification (`Negative = 0`, `Positive = 1`)  
**Dataset:** [IMDB 50K Movie Reviews (`stanfordnlp/imdb`)](https://huggingface.co/datasets/stanfordnlp/imdb)

---

## 1. Project Overview & Problem Statement

This project implements an end-to-end, reproducible NLP pipeline to classify English movie reviews as **Positive** or **Negative**. Following the course specification (`AI_Skills_Projects_2026.pdf`), the project compares **one classical NLP baseline** (`TF-IDF + Logistic Regression`) against **six pretrained Hugging Face Transformer models** under identical data splits (`SEED = 42`) and comparable training budgets, supported by **LIME explainability**, a **FastAPI** inference backend (`api/`), and an interactive **Gradio Blocks** dashboard (`gui/`).

### Pipeline Architecture
```text
IMDB 50K Dataset ─▶ HTML Cleaning & Deduplication ─▶ Stratified Split (SEED=42)
    ─▶ TF-IDF + LR Baseline & 6 Fine-Tuned Transformers ─▶ Evaluation & LIME
    ─▶ FastAPI Backend (api/app.py) ─▶ Gradio Blocks Dashboard (gui/app.py)
```

---

## 2. Dataset, Cleaning & Train / Validation / Test Split

- **Source:** Hugging Face Datasets — `stanfordnlp/imdb` (Maas et al., ACL 2011; `25,000` train + `25,000` test raw reviews).
- **Preprocessing (`notebooks/00_Data_Preprocessing_Baseline.ipynb`):**
  1. **HTML & Whitespace Cleaning:** Replaces `<br />` tags with spaces, unescapes HTML entities, and collapses redundant whitespace while preserving case and punctuation.
  2. **Leakage-Free Deduplication:** Removed **422 exact duplicates** (including **123 cross-split train/test overlaps**, prioritizing `train`), leaving **49,578 unique reviews** (`24,696` Negative / `49.8%`, `24,882` Positive / `50.2%`).
  3. **Deterministic Split (`SEED = 42`, verified zero overlap):**
     - **Train (`data/splits/train.csv`):** `19,921` reviews (`9,945` Neg, `9,976` Pos) — 80% stratified split of deduplicated train pool.
     - **Validation (`data/splits/val.csv`):** `4,981` reviews (`2,486` Neg, `2,495` Pos) — 20% stratified split for tuning and checkpoint selection.
     - **Test (`data/splits/test.csv`):** `24,676` reviews (`12,265` Neg, `12,411` Pos) — untouched until final test evaluation.

---

## 3. Models & Training Methodology

### Classical Baseline
- **TF-IDF + Logistic Regression** (`notebooks/00_Data_Preprocessing_Baseline.ipynb`):
  - Negation-preserving English stopwords (retaining `not`, `no`, `nor`, `never`, `cannot`, etc.).
  - `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=50000, min_df=2, sublinear_tf=True)`.
  - `LogisticRegression(max_iter=1000, random_state=42)` tuned over `C ∈ {0.1, 1.0, 5.0}` on Validation F1 (`C = 5.0` selected, Val F1 = `0.8974`).

### Pretrained Hugging Face Transformers + LoRA Comparison (Colab T4 GPU)
All transformer notebooks (`notebooks/01`–`07`) share identical fair-comparison settings (`SEED=42`, `MAX_LENGTH=256`, `EPOCHS=3`, `BATCH_SIZE=16`, `LR=2e-5`, `EarlyStoppingCallback(patience=2)`, best checkpoint by Validation F1), auto-mount Google Drive at `/content/drive/MyDrive/English_Sentiment_Analysis/`, resume interrupted epoch checkpoints, and verify staged weights before replacing any existing checkpoint:

| # | Model | Checkpoint | Precision | Notebook |
|---|---|---|---|---|
| 1 | **DistilBERT** | `distilbert-base-uncased` | `fp16` | `notebooks/01_DistilBERT.ipynb` |
| 2 | **BERT-base** | `bert-base-uncased` | `fp16` | `notebooks/02_BERT.ipynb` |
| 3 | **RoBERTa-base** | `roberta-base` | `fp16` | `notebooks/03_RoBERTa.ipynb` |
| 4 | **ALBERT-base-v2** | `albert-base-v2` | `fp16` | `notebooks/04_ALBERT.ipynb` |
| 5 | **ELECTRA-small** | `google/electra-small-discriminator` | `fp16` | `notebooks/05_ELECTRA.ipynb` |
| 6 | **DeBERTa-v3-small** | `microsoft/deberta-v3-small` | `fp32` | `notebooks/06_DeBERTa.ipynb` |
| 7 | **MiniLM-L12** *(New Pool Addition)* | `microsoft/MiniLM-L12-H384-uncased` | `fp16` | `notebooks/07_MiniLM.ipynb` |
| 8 | **DistilBERT LoRA** *(PEFT Bonus)* | `distilbert-base-uncased` + LoRA (`r=8, alpha=16`) | `fp16` | `notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb` |

---

## 4. Evaluation Metrics, LoRA Study & Current Model Comparison

Generated strictly from verified results in `docs/results/*.json`, `artifacts/lora_comparison/`, and saved checkpoints in `models/` via `scripts/evaluate_comparison.py` (no fabricated or extrapolated metrics):

| Model | Training Status | Evaluation Status | Accuracy | Precision | Recall | F1-Score | Inf (ms/sample) | Size (MB) | Params |
|---|---|---|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression (Baseline)** | **Completed (Full Split)** | **Fully Trained & Evaluated** | **0.8893** | **0.8907** | **0.8891** | **0.8899** | **0.0004** | **2.56** | **50,001** |
| **DistilBERT (`distilbert-base-uncased`)** | **Completed (3 Epochs, Tesla T4)** | **Fully Trained & Evaluated** | **0.9154** | **0.9147** | **0.9174** | **0.9160** | **1.9647** | **256.11** | **66,955,010** |
| BERT-base (`bert-base-uncased`) | Pre-Benchmark Checkpoint | Awaiting Full GPU Run | — | — | — | — | — | 418.36 | 109,483,778 |
| RoBERTa-base (`roberta-base`) | Completed (3 Epochs, Tesla T4) | Benchmark Pending | — | — | — | — | — | 478.92 | 124,647,170 |
| ALBERT-base-v2 (`albert-base-v2`) | Completed (3 Epochs, Tesla T4) | Benchmark Pending | — | — | — | — | — | 46.75 | 11,685,122 |
| **ELECTRA-small (`google/electra-small-discriminator`)** | **Completed (3 Epochs, Tesla T4)** | **Fully Trained & Evaluated** | **0.9060** | **0.8937** | **0.9230** | **0.9081** | **51.5829** *(CPU)* | **52.40** | **13,549,314** |
| DeBERTa-v3-small (`microsoft/deberta-v3-small`) | Awaiting Colab GPU | Awaiting Colab GPU | — | — | — | — | — | — | — |
| MiniLM-L12 (`microsoft/MiniLM-L12-H384-uncased`) | Awaiting Colab GPU | Awaiting Colab GPU | — | — | — | — | — | — | 33,360,770 |
| DistilBERT LoRA (`distilbert-base-uncased + LoRA`) | Awaiting Colab GPU | Awaiting Colab GPU | — | — | — | — | — | ~3.40 *(adapter)* | 887,042 *(trainable)* |

### Full Fine-Tuning vs. LoRA (PEFT) Methodology (`notebooks/08_LoRA_vs_Full_Fine_Tuning.ipynb`)
- **Base Model & Target Modules:** Inspected `DistilBertForSequenceClassification` attention layers (`q_lin`, `k_lin`, `v_lin`, `out_lin`) using Hugging Face `peft` (`LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1, bias="none")`).
- **Verified Parameter Efficiency:** Full Fine-Tuning trains **`66,955,010`** parameters (`~256.11 MB` saved model), whereas LoRA trains only **`887,042`** parameters (`1.3075%` of `67,842,052` total wrapped parameters — a **`98.68%` trainable parameter reduction**) with standalone adapter storage of **`~3.40 MB`** (`adapter_config.json` + `adapter_model.safetensors`). Full 3-epoch Colab T4 training metrics export cleanly into `artifacts/lora_comparison/metrics/`.

### Real-Time NLP & Homepage Visualizations
- **Real-Time Live Prediction (`Try the Model` tab):** Enable `"Real-Time Sentiment (Predict While Typing)"` to receive continuously debounced (`250 ms` + `always_last` trigger + sequence-ID stale-response cancellation) Positive/Negative predictions and confidence scores from FastAPI while typing; click `"▶ Analyze Review (with LIME)"` anytime for full word-attribution charts.
- **Homepage Confusion Matrix & LIME Gallery:** Displays live interactive Confusion Matrix & LIME switching per selected model alongside actual saved PNG figures (`docs/figures/cm_*.png` and `docs/figures/lime_*_examples.png`) for every evaluated model.

### Figures & Explainability (LIME)
- EDA & Baseline Figures: `docs/figures/eda_class_distribution.png`, `docs/figures/eda_review_lengths.png`, `docs/figures/cm_tfidf_logreg.png`
- Comparison Charts: `docs/figures/model_comparison_summary.png`, `docs/figures/model_accuracy_comparison.png`, `docs/figures/model_f1_comparison.png`, `docs/model_comparison.csv`
- LIME Explainability: `docs/figures/lime_baseline_examples.png` and interactive HTML files in `docs/explainability/`

---

## 5. Backend & GUI Architecture

### FastAPI Backend (`api/`)
- `api/model_manager.py`: Verifies artifacts on disk (`config.json` + weights + tokenizer for transformers; `*.joblib` for baseline), loads valid models **once at startup**, reads `docs/results/*.json` evaluation status, and excludes missing or corrupted models.
- `api/app.py`:
  - `GET /health` — Service health, loaded count, available model keys, device.
  - `GET /models` — Detailed metadata for verified available models (including `experimental` and `fair_comparison` flags).
  - `POST /predict` — Validates non-empty review text and available model name; returns `sentiment`, `confidence`, `probabilities`, `model`, `model_name`, `experimental`, `warning`, and `inference_ms`.
  - Global JSON exception handlers ensure all 400 / 404 / 422 / 500 errors return valid JSON.

### Gradio Blocks GUI (`gui/`)
- `gui/api_client.py`: Defensive HTTP client (`SENTIMENT_API_URL`, default `http://127.0.0.1:8000`) that inspects `content-type` and response bodies to catch connection errors, HTTP errors, invalid JSON, and unexpected HTML responses safely.
- `gui/app.py`: Dark cinematic Gradio Blocks UI (no local `torch`/`transformers`/`joblib` model loading) connected to FastAPI `GET /models` and `POST /predict`. Clearly displays experimental warnings whenever `bert` is selected or used, and labels saved offline LIME weights as precomputed evaluation references.

---

## 6. Project Folder Structure

```text
English_Sentiment_Analysis/
├── api/
│   ├── __init__.py                 # Windows SSLKEYLOGFILE in-process guard
│   ├── app.py                      # FastAPI endpoints & JSON error handlers
│   ├── model_manager.py            # Startup artifact verification & caching
│   └── schemas.py                  # Pydantic request/response schemas
├── artifacts/
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   ├── training_summary.md
│   └── lora_comparison/            # Full FT vs LoRA configs, adapters, metrics, plots
├── data/
│   ├── README.md
│   └── splits/                     # train.csv (19,921), val.csv (4,981), test.csv (24,676), split_summary.json
├── docs/
│   ├── model_comparison.csv        # Generated cross-model comparison table
│   ├── results/                    # Per-model evaluation JSONs
│   ├── figures/                    # EDA, confusion matrices, LIME, comparison PNGs
│   └── explainability/             # Interactive LIME HTML files
├── gui/
│   ├── __init__.py
│   ├── api_client.py               # Defensive FastAPI HTTP client
│   ├── app.py                      # Dark cinematic Gradio Blocks dashboard (incl. Real-Time NLP & LoRA tab)
│   └── README.md                   # GUI startup guide
├── models/
│   ├── README.md
│   ├── tfidf_logreg/               # Trained baseline artifacts (2.56 MB)
│   ├── distilbert/                 # Trained 3-epoch T4 checkpoint (256.11 MB)
│   ├── bert/                       # Pre-benchmark checkpoint (418.36 MB)
│   ├── roberta/                    # Trained 3-epoch T4 checkpoint (478.92 MB)
│   ├── albert/                     # Trained 3-epoch T4 checkpoint (46.75 MB)
│   └── electra/                    # Trained 3-epoch T4 checkpoint (52.40 MB)
├── notebooks/
│   ├── 00_Data_Preprocessing_Baseline.ipynb
│   ├── 01_DistilBERT.ipynb
│   ├── 02_BERT.ipynb
│   ├── 03_RoBERTa.ipynb
│   ├── 04_ALBERT.ipynb
│   ├── 05_ELECTRA.ipynb
│   ├── 06_DeBERTa.ipynb
│   ├── 07_MiniLM.ipynb             # New MiniLM-L12 experiment
│   ├── 08_LoRA_vs_Full_Fine_Tuning.ipynb  # DistilBERT Full FT vs LoRA PEFT bonus
│   └── archive/                    # Preserved backups of original & duplicate notebooks
├── scripts/
│   ├── evaluate_comparison.py      # Rebuilds model_comparison.csv & comparison charts
│   ├── evaluate_saved_models.py    # Evaluates saved transformer checkpoints on test.csv
│   ├── train_transformers.py       # Standalone GPU training runner
│   └── wait_for_server.py          # Health/port probe used by Start_GUI.bat
├── tests/
│   ├── test_api.py                 # Automated FastAPI & ModelManager tests
│   └── test_gui_integration.py     # Automated GUI-to-API & error-handling tests
├── Start_GUI.bat                   # One-click Windows launcher (FastAPI + Gradio + browser)
├── Stop_GUI.bat                    # Safely stops FastAPI (8000) & Gradio (7860)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 7. Installation & Running Locally

### 1. Environment Setup (Dedicated `.venv`)
```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt --python .venv\Scripts\python.exe
```
> **Windows Antivirus Note:** `api/` and `gui/` automatically clear problematic `SSLKEYLOGFILE` proxy device paths inside the Python process so OpenSSL/Gradio/HTTPX run without changing global Windows settings.

### 2. One-Click Windows Launch (Recommended)
Double-click **`Start_GUI.bat`** in the project root folder (or run `.\Start_GUI.bat` in PowerShell). It automatically reuses `.venv`, avoids duplicate servers, starts FastAPI and Gradio, waits for `/health`, and opens `http://127.0.0.1:7860` in your browser. Double-click **`Stop_GUI.bat`** to stop both servers cleanly.

### 3. Manual Terminal Startup (Optional)
**Terminal 1 — FastAPI Backend:**
```powershell
.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`
- Available Models: `http://127.0.0.1:8000/models`

**Terminal 2 — Gradio GUI:**
```powershell
.venv\Scripts\python.exe -m gui.app --host 127.0.0.1 --port 7860 --api-url http://127.0.0.1:8000
```
- Dashboard URL: `http://127.0.0.1:7860` *(active locally while the servers are running)*

### 4. Example API Prediction Request & Response
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body '{"text":"This movie was absolutely wonderful! Brilliant acting and unforgettable story.","model":"tfidf_logreg"}'
```
Example JSON response:
```json
{
  "sentiment": "Positive",
  "confidence": 0.970643,
  "probabilities": {
    "Negative": 0.029357,
    "Positive": 0.970643
  },
  "model": "tfidf_logreg",
  "model_name": "TF-IDF + Logistic Regression (Baseline)",
  "experimental": false,
  "warning": null,
  "inference_ms": 10.16
}
```

### 5. Run Automated Tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 8. How to Run Transformer Training in Google Colab (T4 GPU)

1. Upload the project folder to Google Drive at:
   `/content/drive/MyDrive/English_Sentiment_Analysis/`
2. Open each notebook (`01_DistilBERT.ipynb` through `06_DeBERTa.ipynb`) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells from top to bottom. Each notebook automatically mounts Drive, verifies the full `19,921 / 4,981 / 24,676` splits, checkpoints each epoch to Drive, verifies staged weights before replacing any older checkpoint, and saves `models/<model>/`, `docs/results/<model>.json`, confusion matrix figures, and LIME outputs to Drive.
4. After running all six notebooks, copy the updated `models/` and `docs/` folders into your local workspace (or sync from Drive), then run:
   ```powershell
   .venv\Scripts\python.exe scripts\evaluate_comparison.py
   .venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
5. Restart the FastAPI server so all seven verified models appear automatically in `/models` and the Gradio GUI.

---

## 9. Team Members & Contributions (Fill In Before Submission)

| Member | Student ID | Primary Responsibilities | Assigned Notebook / Module |
|---|---|---|---|
| `[Member 1 Name]` | `[ID 1]` | Data acquisition, EDA, preprocessing, TF-IDF baseline & DistilBERT | `00_Data_Preprocessing_Baseline.ipynb`, `01_DistilBERT.ipynb` |
| `[Member 2 Name]` | `[ID 2]` | BERT-base fine-tuning, validation & test evaluation | `02_BERT.ipynb` |
| `[Member 3 Name]` | `[ID 3]` | RoBERTa-base fine-tuning, error analysis & LIME | `03_RoBERTa.ipynb` |
| `[Member 4 Name]` | `[ID 4]` | ALBERT-base-v2 fine-tuning, parameter/size trade-off analysis | `04_ALBERT.ipynb` |
| `[Member 5 Name]` | `[ID 5]` | ELECTRA-small fine-tuning, inference latency benchmarking | `05_ELECTRA.ipynb` |
| `[Member 6 Name]` | `[ID 6]` | DeBERTa-v3-small fine-tuning, FastAPI backend & Gradio GUI | `06_DeBERTa.ipynb`, `api/`, `gui/` |
