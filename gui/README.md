# Gradio GUI — Startup & Integration Guide

The Gradio Blocks GUI (`gui/app.py`) preserves the dark cinematic dashboard design from `notebooks/00_Data_Preprocessing_Baseline.ipynb` and delegates all model discovery and sentiment inference to the FastAPI backend (`api/app.py`).

## Prerequisites

Open PowerShell in the repository root and use the existing virtual environment `.venv`:

```powershell
cd C:\Users\PC\Videos\project AI2\English_Sentiment_Analysis_backup_2026-12-06
```

> **Windows Note:** Both `api/` and `gui/` automatically clear problematic antivirus `SSLKEYLOGFILE` device paths inside the Python process at startup, so no global Windows environment changes are required.

---

## Option A — One-Click Launcher (Recommended)

Double-click **`Start_GUI.bat`** (or run `.\Start_GUI.bat` in PowerShell). It starts FastAPI (`http://127.0.0.1:8000`), waits for `/health`, starts the Gradio GUI (`http://127.0.0.1:7860`), and opens the dashboard in your browser. Run **`Stop_GUI.bat`** to stop both local servers cleanly.

---

## Option B — Manual Terminal Startup

### Step 1 — Start the FastAPI Backend

Open **Terminal 1** in the project root and start Uvicorn:

```powershell
.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Verify the backend is ready:
* Swagger UI: `http://127.0.0.1:8000/docs`
* Health Check: `http://127.0.0.1:8000/health`
* Available Models: `http://127.0.0.1:8000/models?include_unavailable=true`

### Step 2 — Launch the Gradio GUI

Open **Terminal 2** in the project root and launch the GUI:

```powershell
.venv\Scripts\python.exe -m gui.app --host 127.0.0.1 --port 7860 --api-url http://127.0.0.1:8000
```

Then open the Gradio dashboard in your browser:
* **Gradio GUI**: `http://127.0.0.1:7860`

### Optional Configuration

By default, the GUI connects to `http://127.0.0.1:8000`. You can override the API URL or GUI host/port using either an environment variable or CLI flags:

```powershell
$env:SENTIMENT_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python.exe -m gui.app --host 127.0.0.1 --port 7860 --api-url http://127.0.0.1:8000
```

---

## Dynamic Model Discovery & Evaluation Sync

* The GUI reads evaluation metrics, confusion matrices, classification reports, ROC/PR probes, and LIME explanations dynamically from `docs/results/*.json`, `artifacts/model_comparison.{csv,json}`, `artifacts/supplemental_eval/`, and `docs/figures/`.
* Models with verified 24,676-review evaluations display **Fully Trained & Evaluated** badges and full metrics.
* `bert` (`models/bert/`) is marked as a **Pre-Benchmark Checkpoint** (`Awaiting Full GPU Run`) in comparison tables because its local weights came from a 1-epoch CPU subset run (`1,500` samples); its live inference works while its full 24,676-review comparison metrics remain pending.
* `deberta` (`models/deberta/`) is marked **Awaiting Colab Training** / **Awaiting Colab GPU** until trained weights are saved locally; the API cleanly returns HTTP `400 model_not_available` if requested.
