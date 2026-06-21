# legacy/ — superseded experiments (not part of the IEEE paper)

These scripts and result summaries are earlier experiment variants that were
**superseded by the controlled unified four-class sentence-pair design** reported
in the paper (`ABSA_IEEE_final_revised.pdf`). They are kept for provenance only.

**Their numbers differ from the paper** and should not be used to reproduce it.
The canonical pipeline lives in the top-level `scripts/` directory.

## What is here and why it was superseded

- **Per-aspect TF-IDF (ASC only), v1/v2** — `train_svm.py`, `train_svm_v2.py`,
  `train_lr.py`, and their `analyze_*.py` / `debug_pengiriman.py`. These trained one
  classifier *per aspect* on mentioned rows only, so they do not perform aspect
  category detection and report much higher sentiment scores than the paper.
- **Per-aspect TF-IDF, four-class ACD** — `train_tfidf_acd.py`, `train_svm_v2_acd.py`,
  `train_lr_acd.py`. Four-class but still one classifier per aspect, not the single
  unified classifier used in the paper.
- **ASC-only three-class IndoBERT / IndoBERTweet** — `train_indobert.py`,
  `train_indobertweet.py`, `analyze_indobert.py`, `analyze_indobertweet.py`. Earlier
  aspect-agnostic three-class models, replaced by the four-class `*_acd` variants.
- **Pseudo-labeling** — `pseudo_label.py` and `data/splits_augmented/`. Data
  augmentation that the paper does not use (it reports manually annotated data only).

Only small text summaries (`summary.csv`, `*metrics*.json`, coefficient/feature CSVs)
are kept; figures, spreadsheets and prediction dumps were dropped.

## Canonical equivalents (top-level `scripts/`)

| Legacy | Canonical (paper) |
|---|---|
| `train_svm.py` / `train_svm_v2.py` / `train_svm_v2_acd.py` | `train_svm_sentpair.py` |
| `train_lr.py` / `train_lr_acd.py` | `train_lr_sentpair.py` |
| `train_indobert.py` | `train_indobert_acd.py` |
| `train_indobertweet.py` | `train_indobertweet_acd.py` |
