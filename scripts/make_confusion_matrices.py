#!/usr/bin/env python3
"""
make_confusion_matrices.py
==========================
Confusion matrix 4-kelas (negatif, netral, positif, tidak_disebut) untuk KEEMPAT
model ABSA terpadu (_acd), disusun dalam grid 2x2:

        [ TF-IDF + SVM ]      [ TF-IDF + LR ]
        [ IndoBERT     ]      [ IndoBERTweet ]

Sumber: results/extra_analysis/predictions_per_model.csv (format wide; satu kolom
prediksi per model + satu kolom gold). Konsisten dengan Tabel 4.1 karena memakai
prediksi model terpadu *_acd.

Skrip ini hanya MEMBACA file; tidak mengarang angka apa pun.

Jalankan dari root proyek:
    python make_confusion_matrices.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

# KONFIGURASI
PRED_FILE = "results/extra_analysis/predictions_per_model.csv"
GOLD_COL = "gold"

# Urutan menentukan posisi grid: atas-kiri, atas-kanan, bawah-kiri, bawah-kanan.
MODEL_COLS = {
    "TF-IDF + SVM": "pred_svm_acd",
    "TF-IDF + LR": "pred_lr_acd",
    "IndoBERT": "pred_indobert_acd",
    "IndoBERTweet": "pred_indobertweet_acd",
}

OUTPUT_PNG = "results/report_artifacts/confusion_matrices_2x2.png"

LABELS = ["negatif", "netral", "positif", "tidak_disebut"]
LABEL_DISPLAY = ["Negatif", "Netral", "Positif", "Tidak\nDisebut"]

ROW_NORMALIZE = True  # True = recall per baris (skala 0..1 seragam); False = count mentah
CMAP = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#5EEAD4", "#0D9488", "#0C3B39"])
INT_TO_LABEL: dict[int, str] = {}  # isi hanya jika label berupa integer

LABEL_ALIASES = {
    "negatif": "negatif", "negative": "negatif", "neg": "negatif",
    "netral": "netral", "neutral": "netral", "neu": "netral",
    "positif": "positif", "positive": "positif", "pos": "positif",
    "tidak_disebut": "tidak_disebut", "tidak disebut": "tidak_disebut",
    "tidak-disebut": "tidak_disebut", "tidakdisebut": "tidak_disebut",
    "not_mentioned": "tidak_disebut", "not mentioned": "tidak_disebut",
    "notmentioned": "tidak_disebut", "absent": "tidak_disebut",
    "none": "tidak_disebut", "nan": "tidak_disebut", "na": "tidak_disebut",
    "tidak_relevan": "tidak_disebut",
}


def normalize_label(value, where: str) -> str:
    if isinstance(value, (int, np.integer)) or (
        isinstance(value, float) and float(value).is_integer() and not isinstance(value, bool)
    ):
        iv = int(value)
        if iv in INT_TO_LABEL:
            return INT_TO_LABEL[iv]
        raise SystemExit(
            f"[ERROR] Label integer '{iv}' di kolom {where}, tapi INT_TO_LABEL kosong.\n"
            f"        Isi INT_TO_LABEL sesuai encoding-mu."
        )
    key = str(value).strip().lower()
    if key in LABEL_ALIASES:
        return LABEL_ALIASES[key]
    if key in LABELS:
        return key
    raise SystemExit(
        f"[ERROR] Label tak dikenal '{value}' di kolom {where}.\n"
        f"        Tambahkan ke LABEL_ALIASES atau perbaiki data."
    )


def plot_confusion(ax, gold, pred, title: str):
    cm = confusion_matrix(gold, pred, labels=LABELS)
    support = cm.sum(axis=1)
    if ROW_NORMALIZE:
        with np.errstate(divide="ignore", invalid="ignore"):
            display = np.nan_to_num(cm / support[:, None])
        vmin, vmax = 0.0, 1.0
    else:
        display = cm.astype(float)
        vmin, vmax = 0.0, float(cm.max() if cm.max() > 0 else 1)

    im = ax.imshow(display, cmap=CMAP, vmin=vmin, vmax=vmax, aspect="equal")
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    ax.set_title(f"{title}   (acc {acc:.3f})", fontsize=13, fontweight="bold", pad=10, color="#1E293B")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABEL_DISPLAY, fontsize=9, color="#475569")
    ax.set_yticklabels(LABEL_DISPLAY, fontsize=9, color="#475569")
    ax.set_xlabel("Prediksi", fontsize=10, color="#475569")
    ax.set_ylabel("Aktual (gold)", fontsize=10, color="#475569")

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            shade = display[i, j] / (vmax if vmax else 1)
            txt_color = "#FFFFFF" if shade > 0.55 else "#1E293B"
            main = f"{display[i, j]:.2f}" if ROW_NORMALIZE else f"{int(cm[i, j])}"
            ax.text(j, i - 0.12, main, ha="center", va="center",
                    fontsize=12, fontweight="bold", color=txt_color)
            if ROW_NORMALIZE:
                ax.text(j, i + 0.22, f"n={cm[i, j]}", ha="center", va="center",
                        fontsize=7.5, color=txt_color)
        if support[i] == 0:
            ax.text(len(LABELS) - 0.5, i, "(tdk ada\ngold)", ha="left", va="center",
                    fontsize=7, color="#94A3B8")

    ax.set_xticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.grid(which="minor", color="#E2E8F0", linewidth=1)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def main():
    if not os.path.exists(PRED_FILE):
        raise SystemExit(f"[ERROR] File tidak ditemukan: {PRED_FILE}")
    df = pd.read_csv(PRED_FILE)

    missing = [c for c in [GOLD_COL, *MODEL_COLS.values()] if c not in df.columns]
    if missing:
        raise SystemExit(f"[ERROR] Kolom hilang di {PRED_FILE}: {missing}\nKolom ada: {list(df.columns)}")

    # Transparansi: tampilkan nilai mentah sebelum normalisasi.
    print(f"[INFO] {PRED_FILE}: {len(df)} baris")
    print(f"[INFO] nilai unik gold ({GOLD_COL}): {sorted(map(str, df[GOLD_COL].dropna().unique()))}")
    for name, col in MODEL_COLS.items():
        print(f"[INFO] nilai unik {col}: {sorted(map(str, df[col].dropna().unique()))}")

    os.makedirs(os.path.dirname(OUTPUT_PNG) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    axes = axes.ravel()
    last_im = None

    gold = [normalize_label(v, GOLD_COL) for v in df[GOLD_COL].tolist()]
    for ax, (name, col) in zip(axes, MODEL_COLS.items()):
        pred = [normalize_label(v, col) for v in df[col].tolist()]
        last_im = plot_confusion(ax, gold, pred, name)
        acc = np.mean([g == p for g, p in zip(gold, pred)])
        print(f"[OK] {name} ({col}): acc 4-kelas = {acc:.3f}")

    for extra_ax in axes[len(MODEL_COLS):]:
        extra_ax.axis("off")

    mode = "dinormalisasi per baris = recall per kelas" if ROW_NORMALIZE else "jumlah mentah (count)"
    fig.suptitle(f"Confusion Matrix 4-Kelas per Model (test set; {mode})",
                 fontsize=15, fontweight="bold", color="#0C3B39", y=0.98)
    fig.tight_layout(rect=(0, 0.02, 0.92, 0.95))

    if last_im is not None:
        cbar_ax = fig.add_axes((0.94, 0.12, 0.018, 0.74))
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=8, color="#94A3B8")
        cbar.outline.set_visible(False)

    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\n[DONE] Tersimpan: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
