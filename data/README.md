# Dataset Directory

This project uses the **IMDB 50K Movie Reviews** dataset (`stanfordnlp/imdb` on Hugging Face Datasets; Maas et al., ACL 2011).

- **Source:** [https://huggingface.co/datasets/stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)
- **Configuration / Version:** `plain_text` (`0.0.0`, cached hash `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`)
- **Task:** Binary Sentiment Classification (`0 = Negative`, `1 = Positive`)
- **Raw Dimensions:** `50,000` labeled reviews (`25,000` train + `25,000` test; `25,000` Negative / `25,000` Positive)
- **Cleaned & Deduplicated Dimensions:** `49,578` unique reviews (`24,696` Negative / `24,882` Positive)

---

## Directory Structure & File Descriptions

```text
data/
├── README.md
├── raw/
│   └── imdb_raw_50k.csv          # 50,000 untouched raw reviews (columns: text, label, orig_split)
├── processed/
│   └── cleaned_imdb.csv          # 49,578 cleaned & deduplicated reviews (columns: text, label, orig_split)
└── splits/
    ├── train.csv                 # 19,921 reviews (9,945 Negative, 9,976 Positive)
    ├── val.csv                   # 4,981 reviews  (2,486 Negative, 2,495 Positive)
    ├── test.csv                  # 24,676 reviews (12,265 Negative, 12,411 Positive)
    └── split_summary.json        # Deterministic split & deduplication summary metadata
```

---

## Download & Regeneration Instructions

1. **Pre-Integrated Local Files:** Both `data/raw/imdb_raw_50k.csv` and `data/processed/cleaned_imdb.csv` (alongside `data/splits/`) are already integrated locally so `notebooks/00_Baseline_TFIDF_LogReg.ipynb` runs directly from project-relative paths without requiring network access.
2. **Automatic Download Fallback:** If `data/raw/imdb_raw_50k.csv` is absent, notebooks automatically load `stanfordnlp/imdb` via Hugging Face `datasets` (`load_dataset("stanfordnlp/imdb")`, using `HF_DATASETS_OFFLINE=1` when cached offline) without requiring API keys or hardcoded credentials. The `50,000`-row `unsupervised` split is intentionally excluded.

---

## Preprocessing & Split Methodology

1. **HTML & Whitespace Cleaning (`clean_review_text`):** Replaces `<br />` HTML line breaks with spaces, unescapes HTML entities (`html.unescape`), and normalizes whitespace while preserving original casing, punctuation, and negation words (`not`, `no`, `nor`, `never`, `cannot`, `n't`).
2. **Leakage-Free Deduplication:** Concatenates `train` before `test` and drops exact cleaned-text duplicates keeping `"first"`, removing **422 duplicates** (`98` within train, `201` within test, and **123 cross-split overlaps**), guaranteeing zero text overlap between training/validation and test sets.
3. **Deterministic Stratified Split (`SEED = 42`):** The `24,902`-row deduplicated train pool is split **80% Train (`19,921`) / 20% Validation (`4,981`)** via `train_test_split(..., stratify=label, random_state=42)`. The `24,676`-row deduplicated test pool (`data/splits/test.csv`) remains completely untouched for final evaluation across all models.
