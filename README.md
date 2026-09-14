# Aspect-Based Sentiment Analysis of Indonesian E-Commerce Reviews

A unified four-class, sentence-pair approach to Aspect-Based Sentiment Analysis (ABSA)
on Indonesian Tokopedia product reviews, covering five aspects: **product quality,
price, shipping, seller service, and packaging**.

Four models — TF-IDF + SVM, TF-IDF + Logistic Regression, IndoBERT, and IndoBERTweet —
are trained and evaluated under one identical unified four-class
(`negative / neutral / positive / not-mentioned`) sentence-pair formulation that fuses
Aspect Category Detection (ACD) and Aspect Sentiment Classification (ASC). Holding the
input format constant isolates the effect of the representation.

**Paper:** `ABSA_IEEE_final_revised.pdf` (linked from the report).
**Authors:** Valentino Allen Prasetyo, Michael Hendrilie (Bina Nusantara University).

## Headline results

Contextual models clearly outperform the lexical baselines, while the two BERT variants
are statistically indistinguishable (McNemar, p = 0.13). Test-set figures (paper Table II):

| Model | ACD mentioned-F1 | ASC macro-F1 |
|---|---|---|
| TF-IDF + SVM | 0.401 | 0.345 |
| TF-IDF + LR | 0.446 | 0.537 |
| IndoBERT | 0.789 | 0.794 |
| IndoBERTweet | 0.815 | 0.790 |

Research questions: **RQ1** lexical vs contextual; **RQ2** implicit-aspect detection via the
sentence-pair format; **RQ3** cross-domain stability.

## Repository structure.

```
.
├── scripts/                     # Canonical pipeline (reproduces the paper)
│   ├── preprocessing.py             # text cleaning + 70/15/15 review-level split
│   ├── generate_acd_dataset.py      # build the 4-class splits_acd/
│   ├── fase1_data_collection.py     # (optional) Kaggle/HF data collection
│   ├── train_tfidf_sentpair.py      # engine: unified TF-IDF sentence-pair
│   ├── train_svm_sentpair.py        # SVM  -> models/svm_sp, results/svm_sp
│   ├── train_lr_sentpair.py         # LR   -> models/lr_sp,  results/lr_sp
│   ├── train_indobert_acd.py        # engine: unified 4-class BERT
│   ├── train_indobertweet_acd.py    # IndoBERTweet wrapper over the BERT engine
│   ├── evaluate_acd_suite.py        # supplementary ACD/ASC evaluation
│   ├── extra_analysis_acd.py        # per-model test predictions + cross-domain + McNemar
│   ├── recompute_controlled.py      # paper Tables I-V -> results/controlled_report/
│   ├── export_error_analysis.py     # paper Table VII   -> results/error_analysis/
│   ├── regen_report_artifacts.py    # paper figures (Fig. 5 etc.)
│   ├── make_confusion_matrices.py   # paper Fig. 2 confusion matrix
│   └── inspect_results.py           # results/ diagnostic utility
├── absa_app/                    # Streamlit web app (see absa_app/README.md)
├── data/
│   ├── annotated/                   # manual annotations (tracked)
│   └── processed/splits*/           # train/val/test splits (tracked)
├── results/                     # small cited intermediates (tables, predictions JSON/CSV)
├── legacy/                      # superseded experiments — NOT the paper (see legacy/README.md)
├── models/                      # trained checkpoints (gitignored; ~1.8 GB)
└── requirements.txt
```

## Setup

Developed on **Python 3.14**. The pinned `requirements.txt` was also validated to resolve
on Python 3.11/3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notes:
- **Stemming was omitted** because PySastrawi is incompatible with Python 3.14; the
  comprehensive slang normalization is used instead (see paper §III.B).
- **Kaggle credentials** (only for the optional data-collection step) live outside the
  repo in `~/.kaggle/kaggle.json`, never committed.

## Reproduce the paper

The repository ships the small cited intermediates, so all paper tables and figures can be
regenerated **without retraining and without the model checkpoints**:

```bash
python scripts/recompute_controlled.py     # Tables I-V  -> results/controlled_report/
python scripts/export_error_analysis.py    # Table VII   -> results/error_analysis/
python scripts/make_confusion_matrices.py  # Fig. 2      -> results/report_artifacts/
python scripts/regen_report_artifacts.py   # Fig. 5 etc. -> results/report_artifacts/
```

`regen_report_artifacts.py` re-renders Fig. 5 from the committed
`results/report_artifacts/lr_coef_top_features.json` when `models/lr_acd/` is absent.

### Full retrain from scratch

```bash
python scripts/preprocessing.py
python scripts/generate_acd_dataset.py
python scripts/train_svm_sentpair.py        # set quick=False for full grid / paper numbers
python scripts/train_lr_sentpair.py         # set quick=False
python scripts/train_indobert_acd.py
python scripts/train_indobertweet_acd.py
python scripts/extra_analysis_acd.py        # rebuilds results/extra_analysis/predictions_per_model.csv
python scripts/recompute_controlled.py      # ... then the analysis steps above
```

Rebuilding the prediction file and Fig. 5 from scratch additionally trains the legacy
per-aspect ACD models `svm_acd` / `lr_acd` (run from `legacy/`); the controlled lexical
rows themselves come from `svm_sp` / `lr_sp`.

## Run the web app

```bash
streamlit run absa_app/app/streamlit_app.py
```

Run from the project root so `models/...` paths resolve (or set `ABSA_PROJECT_ROOT`).
See [absa_app/README.md](absa_app/README.md) for details.

## Models and data

- **Model checkpoints** (~1.8 GB) are gitignored and produced by the training scripts above.
  The contextual models fine-tune `indobenchmark/indobert-base-p1` and
  `indolem/indobertweet-base-uncased` from the HuggingFace Hub.
- **Raw datasets** (`data/raw/`) are gitignored. The corpus is drawn from three public
  Kaggle datasets:
  [farhan999/tokopedia-product-reviews](https://www.kaggle.com/datasets/farhan999/tokopedia-product-reviews),
  [silviamargareta/dataset-review](https://www.kaggle.com/datasets/silviamargareta/dataset-review),
  [salmanabdu/tokopedia-product-reviews-2025](https://www.kaggle.com/datasets/salmanabdu/tokopedia-product-reviews-2025).
- **Manual annotations** and the processed train/val/test splits are tracked under `data/`.
