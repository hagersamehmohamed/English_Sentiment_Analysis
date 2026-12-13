# Model Training & Evaluation Summary

Generated strictly from verified checkpoints in `models/` and evaluation outputs in `docs/results/*.json`.

| Model | Type | Training Status | Evaluation Status | Accuracy | Precision | Recall | F1-Score | Train (s) | Inf (ms/sample) | Speed (samples/s) | Size (MB) | Params | Eval Date |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (Baseline) | Classical Baseline | Completed (Full Train Split) | Evaluated (Full Fair Test Split) | 0.8893 | 0.8907 | 0.8891 | 0.8899 | 21.94 | 0.0004 | 2,372,692.3 | 2.56 | 50,001 | 2026-12-06 21:23:40 UTC |
| DistilBERT | Transformer | Not Trained (Pending Colab GPU) | Pending | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| BERT-base | Transformer | Partial (1-Epoch CPU Subset) | Not Evaluated (Missing Eval JSON) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| RoBERTa-base | Transformer | Not Trained (Pending Colab GPU) | Pending | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ALBERT | Transformer | Not Trained (Pending Colab GPU) | Pending | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| ELECTRA | Transformer | Not Trained (Pending Colab GPU) | Pending | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| DeBERTa-v3 | Transformer | Not Trained (Pending Colab GPU) | Pending | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
