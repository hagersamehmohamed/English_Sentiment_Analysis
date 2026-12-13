# Dataset Directory

This project uses the **IMDB 50K Movie Reviews** dataset (`stanfordnlp/imdb` on Hugging Face Datasets).

- **Source**: [https://huggingface.co/datasets/stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al., ACL 2011)
- **Task**: Binary Sentiment Classification (`0 = Negative`, `1 = Positive`)
- **Size**: 50,000 labeled reviews (25,000 train + 25,000 test originally; exact duplicates are inspected and removed during preprocessing).

## Automatic Download

You do **not** need to download the dataset manually. Running `notebooks/00_Data_Preprocessing_Baseline.ipynb` (or any individual model notebook `01`–`06` standalone in Google Colab) automatically downloads the dataset via Hugging Face `datasets`, cleans HTML tags, removes exact duplicates, and creates a reproducible stratified `train / validation / test` split (`SEED = 42`) under `data/splits/`.
