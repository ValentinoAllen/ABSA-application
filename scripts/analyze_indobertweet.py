"""
Model 4 — Analisis Hasil IndoBERTweet
COMP6885001 — Natural Language Processing

Generates:
  - results/indobertweet/confusion_matrix_combined.png   (5 subplot per aspek)
  - results/indobertweet/per_class_f1.png                (bar chart F1 per kelas per aspek)
  - results/indobertweet/error_analysis.xlsx             (semua misclassification + tipe error)
  - results/indobertweet/error_summary.csv               (rekap polar reversal per aspek)
  - results/indobertweet/comparison_baselines.csv        (SVM v2, LR, IndoBERT, IndoBERTweet side-by-side)
"""

import json
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "indobertweet"
SVM_RESULTS = PROJECT_ROOT / "results" / "svm_v2" / "summary.csv"
LR_RESULTS = PROJECT_ROOT / "results" / "lr" / "summary.csv"
INDOBERT_RESULTS = PROJECT_ROOT / "results" / "indobert" / "summary.csv"

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}


def plot_confusion_matrices(metrics: dict, out_path: Path) -> None:
    """Combined confusion matrix figure (5 subplot)."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    per_aspect = metrics["test"]["per_aspect"]
    for i, asp in enumerate(ASPECTS):
        ax = axes[i]
        if asp not in per_aspect:
            ax.set_title(f"{asp}\n(no data)")
            ax.axis("off")
            continue
        m = per_aspect[asp]
        cm = np.array(m["confusion_matrix"])
        labels = m["confusion_labels"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
            annot_kws={"size": 11},
        )
        ax.set_title(
            f"{asp.replace('_', ' ').title()}\n"
            f"({m['task_type']}, macro F1={m['macro_f1']:.3f})",
            fontsize=10,
        )
        ax.set_xlabel("Prediksi", fontsize=9)
        ax.set_ylabel("Aktual", fontsize=9)
    fig.suptitle("Model 4 (IndoBERTweet) — Confusion Matrix per Aspek pada Test Set", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] confusion matrix → {out_path}")


def plot_per_class_f1(metrics: dict, out_path: Path) -> None:
    """Bar chart F1 per kelas per aspek."""
    rows = []
    for asp in ASPECTS:
        m = metrics["test"]["per_aspect"].get(asp)
        if not m:
            continue
        for cls, f1 in m["per_class_f1"].items():
            rows.append({"aspect": asp, "class": cls, "f1": f1})
    df = pd.DataFrame(rows)
    if df.empty:
        print("[plot] tidak ada data F1 per kelas")
        return

    pivot = df.pivot(index="aspect", columns="class", values="f1")
    # Order kolom: negatif, netral, positif
    col_order = [c for c in ["negatif", "netral", "positif"] if c in pivot.columns]
    pivot = pivot[col_order]
    # Order baris: ASPECTS
    pivot = pivot.reindex([a for a in ASPECTS if a in pivot.index])

    fig, ax = plt.subplots(figsize=(11, 5))
    pivot.plot(kind="bar", ax=ax, color=["#e74c3c", "#95a5a6", "#2ecc71"][:len(col_order)])
    ax.set_title("Model 4 (IndoBERTweet) — F1 Score per Kelas per Aspek", fontsize=12)
    ax.set_ylabel("F1 Score")
    ax.set_xlabel("Aspek")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Kelas Sentimen", loc="lower right")
    ax.axhline(0.75, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(len(pivot) - 0.5, 0.76, "target 0.75", color="grey", fontsize=8, va="bottom")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] F1 per kelas → {out_path}")


def error_analysis(predictions_csv: Path, out_xlsx: Path, out_summary: Path) -> None:
    """Tag tipe kesalahan: polar_reversal, neutral_confusion, dst."""
    df = pd.read_csv(predictions_csv)
    errors = df[~df["correct"]].copy()

    def classify_error(row):
        label = row["label"]
        pred = row["pred"]
        if {label, pred} == {"positif", "negatif"}:
            return "polar_reversal"
        if "netral" in (label, pred):
            return "neutral_confusion"
        return "other"

    errors["error_type"] = errors.apply(classify_error, axis=1)

    # Per-aspect error summary
    summary_rows = []
    for asp in ASPECTS:
        n_total = (df["aspect"] == asp).sum()
        asp_errors = errors[errors["aspect"] == asp]
        n_err = len(asp_errors)
        n_polar = (asp_errors["error_type"] == "polar_reversal").sum()
        n_neutral = (asp_errors["error_type"] == "neutral_confusion").sum()
        n_other = (asp_errors["error_type"] == "other").sum()
        summary_rows.append(
            {
                "aspect": asp,
                "n_test": int(n_total),
                "n_errors": int(n_err),
                "error_rate": float(n_err / n_total) if n_total else float("nan"),
                "polar_reversal": int(n_polar),
                "pct_polar_of_errors": float(n_polar / n_err) if n_err else float("nan"),
                "neutral_confusion": int(n_neutral),
                "other": int(n_other),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_summary, index=False)
    print(f"[errors] summary → {out_summary}")

    # Excel detail (1 sheet per aspect)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        for asp in ASPECTS:
            asp_errors = errors[errors["aspect"] == asp].copy()
            if asp_errors.empty:
                continue
            asp_errors = asp_errors.sort_values("error_type")
            cols_order = [
                "aspect",
                "label",
                "pred",
                "error_type",
                "prob_negatif",
                "prob_netral",
                "prob_positif",
                "review_clean",
            ]
            asp_errors[cols_order].to_excel(
                writer, sheet_name=asp[:31], index=False
            )
    print(f"[errors] detail → {out_xlsx}")


def _resolve_summary_columns(df: pd.DataFrame, source_name: str) -> Tuple[str, str]:
    """Resolve aspect & macro_f1 column names dari berbagai konvensi.

    Saat ini tiga script training menggunakan skema berbeda:
      - svm_v2: 'Aspek' (kapital), 'Macro F1' (spasi)
      - lr:     'aspect' (lower), 'test_macro_f1'
      - indobert: 'aspect' (lower), 'macro_f1'
    Resolver ini tahan terhadap variasi tersebut.
    """
    aspect_candidates = ["aspect", "Aspek", "aspect_name", "Aspect"]
    macro_candidates = [
        "macro_f1",
        "Macro F1",
        "test_macro_f1",
        "test_macro_F1",
        "macro_F1",
    ]
    aspect_col = next((c for c in aspect_candidates if c in df.columns), None)
    macro_col = next((c for c in macro_candidates if c in df.columns), None)
    if aspect_col is None or macro_col is None:
        raise KeyError(
            f"[{source_name}] Tidak bisa resolve kolom aspect/macro_f1. "
            f"Kolom aktual: {list(df.columns)}. "
            f"Cek apakah file summary punya skema yang dikenal."
        )
    return aspect_col, macro_col


def comparison_table(metrics: dict, out_path: Path) -> None:
    """Tabel side-by-side: SVM v2 vs LR vs IndoBERT per aspek + rata-rata."""
    rows = []
    per_aspect = metrics["test"]["per_aspect"]

    # Load baselines kalau ada, dengan resolver yang tahan terhadap skema berbeda
    svm_info = None
    lr_info = None
    indobert_info = None
    if SVM_RESULTS.exists():
        svm_df = pd.read_csv(SVM_RESULTS)
        svm_asp, svm_macro = _resolve_summary_columns(svm_df, "svm_v2")
        svm_info = (svm_df, svm_asp, svm_macro)
        print(f"[compare] svm_v2 columns resolved: aspect='{svm_asp}', macro='{svm_macro}'")
    if LR_RESULTS.exists():
        lr_df = pd.read_csv(LR_RESULTS)
        lr_asp, lr_macro = _resolve_summary_columns(lr_df, "lr")
        lr_info = (lr_df, lr_asp, lr_macro)
        print(f"[compare] lr columns resolved: aspect='{lr_asp}', macro='{lr_macro}'")
    if INDOBERT_RESULTS.exists():
        ib_df = pd.read_csv(INDOBERT_RESULTS)
        ib_asp, ib_macro = _resolve_summary_columns(ib_df, "indobert")
        indobert_info = (ib_df, ib_asp, ib_macro)
        print(f"[compare] indobert columns resolved: aspect='{ib_asp}', macro='{ib_macro}'")
    else:
        print(f"[compare] PERINGATAN: {INDOBERT_RESULTS} tidak ditemukan — kolom IndoBERT dilewati.")

    for asp in ASPECTS:
        bert_macro = per_aspect.get(asp, {}).get("macro_f1", float("nan"))
        row = {"aspect": asp, "indobertweet_macro_f1": bert_macro}
        if svm_info is not None:
            svm_df, svm_asp, svm_macro = svm_info
            match = svm_df[svm_df[svm_asp] == asp]
            row["svm_v2_macro_f1"] = float(match[svm_macro].iloc[0]) if len(match) else float("nan")
        if lr_info is not None:
            lr_df, lr_asp, lr_macro = lr_info
            match = lr_df[lr_df[lr_asp] == asp]
            row["lr_macro_f1"] = float(match[lr_macro].iloc[0]) if len(match) else float("nan")
        if indobert_info is not None:
            ib_df, ib_asp, ib_macro = indobert_info
            match = ib_df[ib_df[ib_asp] == asp]
            row["indobert_macro_f1"] = float(match[ib_macro].iloc[0]) if len(match) else float("nan")
        rows.append(row)

    df = pd.DataFrame(rows)
    # Mean row
    mean_row = {"aspect": "RATA-RATA"}
    for c in df.columns[1:]:
        mean_row[c] = df[c].mean()
    df.loc[len(df)] = mean_row

    # Delta IndoBERTweet vs baseline lain (kalau ada)
    if "lr_macro_f1" in df.columns:
        df["delta_vs_lr"] = df["indobertweet_macro_f1"] - df["lr_macro_f1"]
    if "svm_v2_macro_f1" in df.columns:
        df["delta_vs_svm"] = df["indobertweet_macro_f1"] - df["svm_v2_macro_f1"]
    if "indobert_macro_f1" in df.columns:
        df["delta_vs_indobert"] = df["indobertweet_macro_f1"] - df["indobert_macro_f1"]

    df.to_csv(out_path, index=False)
    print(f"[compare] tabel perbandingan → {out_path}")
    print(df.to_string(index=False))


def main():
    metrics_path = RESULTS_DIR / "metrics.json"
    pred_path = RESULTS_DIR / "predictions_test.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Belum ada {metrics_path}. Jalankan train_indobertweet.py lebih dulu."
        )
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Belum ada {pred_path}. Jalankan train_indobertweet.py lebih dulu."
        )

    with open(metrics_path) as f:
        metrics = json.load(f)

    print(f"\n=== Test overall macro F1: {metrics['test']['overall_macro_f1']:.4f} ===")
    print(f"=== Test avg macro per-aspect: {metrics['test']['avg_macro_per_aspect']:.4f} ===\n")

    plot_confusion_matrices(metrics, RESULTS_DIR / "confusion_matrix_combined.png")
    plot_per_class_f1(metrics, RESULTS_DIR / "per_class_f1.png")
    error_analysis(
        pred_path,
        RESULTS_DIR / "error_analysis.xlsx",
        RESULTS_DIR / "error_summary.csv",
    )
    comparison_table(metrics, RESULTS_DIR / "comparison_baselines.csv")

    print("\n✅ Analisis selesai.")


if __name__ == "__main__":
    main()