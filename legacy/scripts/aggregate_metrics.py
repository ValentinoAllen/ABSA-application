"""
Hitung agregat metrik lintas-aspek untuk Tabel 4.1 laporan.
Membaca metrics.json yang sudah ada (tidak perlu re-train).

Usage:
    python scripts/aggregate_metrics.py

Output: cetak tabel rata-rata Macro F1, Micro F1, Precision, Recall, Accuracy
        untuk SVM dan LR — siap copy-paste ke Tabel 4.1 laporan.
"""

import json
from pathlib import Path


def aggregate(metrics_path: Path, model_name: str):
    with open(metrics_path) as f:
        metrics = json.load(f)

    rows = []
    for aspect, m in metrics.items():
        test = m.get("test", {})
        rows.append({
            "aspect":    aspect,
            "n_test":    test.get("n_samples", m.get("n_test", 0)),
            "macro_f1":  test.get("macro_f1", 0.0),
            "micro_f1":  test.get("micro_f1", 0.0),
            "precision": test.get("macro_precision", 0.0),
            "recall":    test.get("macro_recall",    0.0),
        })

    print(f"\n{'=' * 70}")
    print(f"  {model_name}")
    print(f"{'=' * 70}")
    print(f"  {'Aspek':<20} {'n_test':>7} {'Macro F1':>10} {'Micro F1':>10} {'Prec':>8} {'Recall':>8}")
    for r in rows:
        print(f"  {r['aspect']:<20} {r['n_test']:>7d} {r['macro_f1']:>10.4f} "
              f"{r['micro_f1']:>10.4f} {r['precision']:>8.4f} {r['recall']:>8.4f}")

    # Simple arithmetic mean across aspects (untuk Tabel 4.1 laporan)
    n = len(rows)
    avg = {
        "macro_f1":  sum(r["macro_f1"]  for r in rows) / n,
        "micro_f1":  sum(r["micro_f1"]  for r in rows) / n,
        "precision": sum(r["precision"] for r in rows) / n,
        "recall":    sum(r["recall"]    for r in rows) / n,
    }
    # Accuracy = micro F1 untuk multiclass single-label
    avg["accuracy"] = avg["micro_f1"]

    print(f"\n  RATA-RATA LINTAS-ASPEK (untuk Tabel 4.1):")
    print(f"    Macro F1  = {avg['macro_f1']:.4f}")
    print(f"    Micro F1  = {avg['micro_f1']:.4f}")
    print(f"    Precision = {avg['precision']:.4f}  (macro-averaged)")
    print(f"    Recall    = {avg['recall']:.4f}  (macro-averaged)")
    print(f"    Accuracy  = {avg['accuracy']:.4f}  (= Micro F1)")
    print(f"\n  Baris untuk Tabel 4.1 ({model_name}):")
    print(f"    | {avg['macro_f1']:.4f} | {avg['micro_f1']:.4f} | "
          f"{avg['precision']:.4f} | {avg['recall']:.4f} | {avg['accuracy']:.4f} |")


def main():
    svm = Path("legacy/results/svm/metrics.json")
    lr  = Path("legacy/results/lr/metrics.json")

    if svm.exists():
        aggregate(svm, "Model 1: TF-IDF + SVM (RBF)")
    else:
        print(f"[skip] {svm} tidak ditemukan.")

    if lr.exists():
        aggregate(lr, "Model 2: TF-IDF + LR (L2, Opsi B)")
    else:
        print(f"[skip] {lr} tidak ditemukan.")


if __name__ == "__main__":
    main()
