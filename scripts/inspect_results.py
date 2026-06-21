#!/usr/bin/env python3
"""
inspect_results.py
==================
Memetakan seluruh CSV di dalam results/ dan menandai mana yang merupakan file
prediksi 4-kelas (memuat 'tidak_disebut') vs 3-kelas (ASC saja). Tujuannya
menentukan file mana yang harus dipakai untuk confusion matrix 4-kelas.

Skrip ini hanya MEMBACA file; tidak mengubah apa pun, tidak mengarang angka.

Jalankan dari root proyek (yang memuat folder results/):
    python inspect_results.py
"""

import glob
import os

import pandas as pd

RESULTS_DIR = "results"

GOLD_CANDIDATES = ["y_true", "gold", "true", "label", "actual", "target", "y", "y_gold"]
PRED_CANDIDATES = ["y_pred", "pred", "prediction", "predicted", "yhat", "y_hat", "pred_label"]

MENTION_MARKERS = ("disebut", "mentioned", "absent")  # penanda kelas tidak_disebut


def find_col(columns, candidates):
    low = {c.lower().strip(): c for c in columns}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def main():
    if not os.path.isdir(RESULTS_DIR):
        raise SystemExit(f"[ERROR] Folder '{RESULTS_DIR}/' tidak ditemukan. Jalankan dari root proyek.")

    csvs = sorted(glob.glob(os.path.join(RESULTS_DIR, "**", "*.csv"), recursive=True))
    if not csvs:
        raise SystemExit(f"[ERROR] Tidak ada CSV di {RESULTS_DIR}/")

    four_class = []  # kandidat untuk CM 4-kelas
    three_class = []

    for path in csvs:
        try:
            df = pd.read_csv(path, nrows=20000)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {path}: {e}\n")
            continue

        gcol = find_col(df.columns, GOLD_CANDIDATES)
        pcol = find_col(df.columns, PRED_CANDIDATES)
        print(path)
        print(f"    kolom : {list(df.columns)}")
        print(f"    baris : {len(df)}   | gold={gcol}  pred={pcol}")

        if gcol and pcol:
            vals = set(
                str(v).strip().lower()
                for v in pd.concat([df[gcol], df[pcol]], ignore_index=True).dropna().unique()
            )
            is_4 = any(any(m in v for m in MENTION_MARKERS) or v == "none" for v in vals)
            print(f"    label : {sorted(vals)}")
            if is_4:
                print("    -> 4-KELAS (ada 'tidak_disebut')  [kandidat CM unified]")
                four_class.append(path)
            else:
                print("    -> 3-kelas (ASC saja, tanpa 'tidak_disebut')")
                three_class.append(path)
        else:
            print("    -> bukan file prediksi (gold/pred tidak lengkap)")
        print()

    print("=" * 70)
    print("RINGKASAN — kandidat file prediksi 4-KELAS untuk make_confusion_matrices.py:")
    if four_class:
        for p in four_class:
            print(f"   {p}")
    else:
        print("   (tidak ada — cek apakah prediksi mentah sudah disimpan dari analyze script)")
    print("\nFile 3-kelas (ASC saja) — untuk CM sentimen 3-kelas opsional:")
    for p in three_class:
        print(f"   {p}")
    print("=" * 70)


if __name__ == "__main__":
    main()
