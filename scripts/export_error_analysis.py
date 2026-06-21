"""Ekspor error analysis dari artefak ACD yang sudah ada (tanpa retrain).

Menghasilkan di results/error_analysis/:
  A) error_cases.csv / error_cases.json  -- kasus gold-mentioned yang minimal satu model salah
  B) per_class_metrics.json               -- P/R/F1/support per kelas per model

Sumber:
  results/extra_analysis/predictions_per_model.csv  (prediksi 4 model + meta, sejajar baris)
  data/processed/splits_acd/test_flat.csv           (review_clean / review_original)
"""
from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PRED_CSV = ROOT / "results" / "extra_analysis" / "predictions_per_model.csv"
TEST_FLAT = ROOT / "data" / "processed" / "splits_acd" / "test_flat.csv"
OUT_DIR = ROOT / "results" / "error_analysis"

CLASSES = ["negative", "neutral", "positive", "tidak_disebut"]
MODELS = ["pred_svm", "pred_lr", "pred_indobert", "pred_indobertweet"]
RENAME = {
    "row": "row_id",
    "pred_indobert_acd": "pred_indobert",
    "pred_indobertweet_acd": "pred_indobertweet",
    "pred_svm_acd": "pred_svm",
    "pred_lr_acd": "pred_lr",
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_CSV).rename(columns=RENAME)
    flat = pd.read_csv(TEST_FLAT)
    assert len(pred) == len(flat), f"row mismatch {len(pred)} vs {len(flat)}"
    # join posisional (sudah terverifikasi sejajar baris-per-baris)
    pred = pred.reset_index(drop=True)
    pred["review_clean"] = flat["review_clean"].values
    pred["review_original"] = flat["review_original"].values
    # sanity: gold dari kedua sumber harus identik
    assert (pred["gold"].values == flat["label"].values).all(), "gold mismatch after join"

    # B) per_class_metrics.json (seluruh test set)
    per_class = {}
    for m in MODELS:
        p, r, f1, sup = precision_recall_fscore_support(
            pred["gold"], pred[m], labels=CLASSES, zero_division=0
        )
        per_class[m] = {
            cls: {
                "precision": round(float(p[i]), 6),
                "recall": round(float(r[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(sup[i]),
            }
            for i, cls in enumerate(CLASSES)
        }
    metrics_out = {
        "source": "computed_from_predictions",
        "note": (
            "report.json (acd_eval) hanya memuat ACD biner (mentioned/none) + ASC macro, "
            "tidak memuat P/R/F1 4-kelas; metrik ini dihitung langsung dari prediksi vs gold "
            "pada seluruh test set."
        ),
        "n_test": int(len(pred)),
        "classes": CLASSES,
        "metrics": per_class,
    }
    (OUT_DIR / "per_class_metrics.json").write_text(
        json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # A) error_cases
    mentioned = pred[pred["gold_mentioned"] == True].copy()  # noqa: E712
    any_wrong = pd.Series(False, index=mentioned.index)
    for m in MODELS:
        any_wrong = any_wrong | (mentioned[m] != mentioned["gold"])
    err = mentioned[any_wrong].copy()

    err["tfidf_both_wrong"] = (err["pred_svm"] != err["gold"]) & (err["pred_lr"] != err["gold"])
    err["bert_both_correct"] = (err["pred_indobert"] == err["gold"]) & (
        err["pred_indobertweet"] == err["gold"]
    )

    def is_reversal(row):
        if row["gold"] not in ("positive", "negative"):
            return False
        opposite = "negative" if row["gold"] == "positive" else "positive"
        return any(row[m] == opposite for m in MODELS)

    err["polarity_reversal"] = err.apply(is_reversal, axis=1)

    # urutkan: (tfidf_both_wrong & bert_both_correct) di atas, lalu polarity_reversal
    err["_sort_key"] = (err["tfidf_both_wrong"] & err["bert_both_correct"]).astype(int)
    err = err.sort_values(
        ["_sort_key", "polarity_reversal"], ascending=[False, False]
    ).drop(columns="_sort_key")

    cols = [
        "row_id", "aspect", "product_category", "is_implicit", "gold",
        "pred_svm", "pred_lr", "pred_indobert", "pred_indobertweet",
        "review_original", "review_clean",
        "tfidf_both_wrong", "bert_both_correct", "polarity_reversal",
    ]
    err = err[cols]
    err.to_csv(OUT_DIR / "error_cases.csv", index=False)
    (OUT_DIR / "error_cases.json").write_text(
        err.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8"
    )

    # ringkasan
    n_gold_mentioned = int(len(mentioned))
    both = err["tfidf_both_wrong"] & err["bert_both_correct"]
    print("=" * 70)
    print("RINGKASAN ERROR ANALYSIS")
    print("=" * 70)
    print(f"gold-mentioned rows           : {n_gold_mentioned}")
    print(f"error cases (>=1 model salah) : {len(err)}")
    print(f"  tfidf_both_wrong            : {int(err['tfidf_both_wrong'].sum())}")
    print(f"  bert_both_correct          : {int(err['bert_both_correct'].sum())}")
    print(f"  tfidf_both_wrong & bert_both_correct : {int(both.sum())}")
    print(f"  polarity_reversal           : {int(err['polarity_reversal'].sum())}")
    print()
    print("5 contoh teratas (tfidf_both_wrong & bert_both_correct):")
    print("-" * 70)
    top = err[both].head(5)
    if top.empty:
        print("  (tidak ada)")
    for _, row in top.iterrows():
        print(f"[row {row['row_id']}] aspect={row['aspect']} | gold={row['gold']} "
              f"| impl={row['is_implicit']} | cat={row['product_category']}")
        print(f"  teks: {row['review_clean']}")
        print(f"  svm={row['pred_svm']}  lr={row['pred_lr']}  "
              f"indobert={row['pred_indobert']}  indobertweet={row['pred_indobertweet']}")
        print("-" * 70)

    print(f"\nFile ditulis ke: {OUT_DIR}")
    for fn in ["error_cases.csv", "error_cases.json", "per_class_metrics.json"]:
        print(f"  - {fn}")


if __name__ == "__main__":
    main()
