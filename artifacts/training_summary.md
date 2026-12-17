# Model Training & Evaluation Summary

Generated strictly from verified checkpoints in `models/` and evaluation outputs in `docs/results/*.json`.

| Model | Type | Training Status | Evaluation Status | Accuracy | Precision | Recall | F1-Score | Train (s) | Inf (ms/sample) | Speed (samples/s) | Size (MB) | Params | Eval Date |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (Baseline) | Classical Baseline | Completed (Full Train Split) | Fully Trained & Evaluated | 0.8893 | 0.8907 | 0.8891 | 0.8899 | 21.94 | 0.0004 | 2,372,692.3 | 2.56 | 50,001 | 2026-12-06 21:23:40 UTC |
| DistilBERT | Transformer | Completed (3 Epochs, Tesla T4) | Fully Trained & Evaluated | 0.9154 | 0.9147 | 0.9174 | 0.9160 | 440.17 | 1.9647 | 509.0 | 256.11 | 66,955,010 | 2026-12-13 15:16:17 UTC |
| BERT-base | Transformer | Pre-Benchmark Checkpoint | Awaiting Full GPU Run | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 418.36 | 109,483,778 | Pending Eval |
| RoBERTa-base | Transformer | Completed (3 Epochs, Tesla T4) | Fully Trained & Evaluated | 0.9387 | 0.9358 | 0.9428 | 0.9393 | N/A | 405.8317 | 2.5 | 478.92 | 124,647,170 | 2026-12-17 02:58:13 UTC |
| ALBERT | Transformer | Completed (3 Epochs, Tesla T4) | Fully Trained & Evaluated | 0.9260 | 0.9208 | 0.9332 | 0.9270 | N/A | 441.2959 | 2.3 | 46.75 | 11,685,122 | 2026-12-16 22:43:20 UTC |
| ELECTRA | Transformer | Completed (3 Epochs, Tesla T4) | Fully Trained & Evaluated | 0.9060 | 0.8937 | 0.9230 | 0.9081 | N/A | 51.5829 | 19.4 | 52.40 | 13,549,314 | 2026-12-14 16:15:56 UTC |
| DeBERTa-v3 | Transformer | Awaiting Colab GPU | Awaiting Colab GPU | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Pending Eval |
| MiniLM | Transformer | Completed (3 Epochs, Tesla T4) | Benchmark Pending | N/A | N/A | N/A | N/A | 414.37 | N/A | N/A | 127.97 | 33,360,770 | Pending Eval |
| DistilBERT LoRA | Transformer | Completed (3 Epochs, Tesla T4) | Fully Trained & Evaluated | 0.9093 | 0.9007 | 0.9212 | 0.9109 | 398.66 | 2.3447 | 426.5 | 4.08 | 67,842,052 | 2026-12-15 13:59:07 UTC |
