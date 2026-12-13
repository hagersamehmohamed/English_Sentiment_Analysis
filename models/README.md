# Saved Models Directory

Trained model checkpoints and vectorizers are saved here automatically when each notebook is executed:

- `models/tfidf_logreg/` — TF-IDF Vectorizer + Logistic Regression baseline (`tfidf_vectorizer.joblib`, `logreg_model.joblib`)
- `models/distilbert/` — Fine-tuned `distilbert-base-uncased` checkpoint & tokenizer
- `models/bert/` — Fine-tuned `bert-base-uncased` checkpoint & tokenizer
- `models/roberta/` — Fine-tuned `roberta-base` checkpoint & tokenizer
- `models/albert/` — Fine-tuned `albert-base-v2` checkpoint & tokenizer
- `models/electra/` — Fine-tuned `google/electra-small-discriminator` checkpoint & tokenizer
- `models/deberta/` — Fine-tuned `microsoft/deberta-v3-small` checkpoint & tokenizer

> **Note**: Large model weight files (`.safetensors`, `.bin`) are excluded from Git via `.gitignore`. Run the corresponding notebooks in Google Colab (or download shared checkpoints to this folder) before loading transformer weights in the Gradio GUI.
