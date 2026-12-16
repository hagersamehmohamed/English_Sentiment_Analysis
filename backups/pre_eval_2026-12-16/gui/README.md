# Gradio GUI — Startup & Integration Guide

The Gradio Blocks GUI (`gui/app.py`) preserves the dark cinematic dashboard design from `notebooks/00_Data_Preprocessing_Baseline.ipynb` and delegates all model discovery and sentiment inference to the FastAPI backend (`api/app.py`).

## Prerequisites

Use the project virtual environment `.venv` from the repository root:

```powershell
cd C:\Users\VICTUS\Downloads\English_Sentiment_Analysis_backup_2026-12-06\English_Sentiment_Analysis_backup_2026-12-06
```

> **Windows Note:** Both `api/` and `gui/` automatically clear problematic antivirus `SSLKEYLOGFILE` device paths inside the Python process at startup, so no global Windows environment changes are required.

---

## Step 1 — Start the FastAPI Backend

Open **Terminal 1** in the project root and start Uvicorn:

```powershell
.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Verify the backend is ready:
* Swagger UI: `http://127.0.0.1:8000/docs`
* Health Check: `http://127.0.0.1:8000/health`
* Available Models: `http://127.0.0.1:8000/models`

---

## Step 2 — Launch the Gradio GUI

Open **Terminal 2** in the project root and launch the GUI:

```powershell
.venv\Scripts\python.exe -m gui.app
```

Then open the Gradio dashboard in your browser:
* **Gradio GUI**: `http://127.0.0.1:7860`

### Optional Configuration

By default, the GUI connects to `http://127.0.0.1:8000`. You can override the API URL or GUI host/port using either an environment variable or CLI flags:

```powershell
# Using an environment variable
$env:SENTIMENT_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m gui.app

# Or using CLI flags
.venv\Scripts\python.exe -m gui.app --host 127.0.0.1 --port 7860 --api-url http://127.0.0.1:8000
```

---

## Available Models & Experimental Notice

* `tfidf_logreg` (**TF-IDF + Logistic Regression (Baseline)**): Fully evaluated on the 24,676-review test split (`Accuracy 0.8893`, `F1 0.8899`).
* `bert` (**BERT-base (`bert-base-uncased`)**): Marked as **Experimental CPU-Subset** in both the model selector and prediction card because it was trained on a 1,500-sample CPU subset for 1 epoch and is missing full evaluation JSON.
* Other Transformer models (`distilbert`, `roberta`, `albert`, `electra`, `deberta`) are intentionally hidden until verified trained artifacts are added.
