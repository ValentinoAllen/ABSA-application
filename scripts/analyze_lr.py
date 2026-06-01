"""
Analisis Model 2: TF-IDF + Logistic Regression (Opsi B — adaptive task type)
COMP6885001 - Aspect-Based Sentiment Analysis

Output: results/lr/analysis/
    ├── combined_confusion_matrix.png
    ├── coefficients_{aspect}.{png,csv}
    ├── error_analysis.xlsx
    ├── per_class_f1.png
    └── svm_vs_lr_comparison.{csv,png}

Catatan: Model 2 LR sudah menggunakan Opsi B (adaptive task type):
  - kualitas_produk, harga          → TERNARY (negative, neutral, positive)
  - pengiriman, layanan_penjual, kemasan → BINARY (negative, positive)
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import confusion_matrix

# ─────────────────────────────────────────────
# CONFIG (mirror dari train_lr.py)
# ─────────────────────────────────────────────
ASPECTS = [
    "kualitas_produk",
    "harga",
    "pengiriman",
    "layanan_penjual",
    "kemasan",
]

TERNARY_ASPECTS = {"kualitas_produk", "harga"}
BINARY_ASPECTS  = {"pengiriman", "layanan_penjual", "kemasan"}

CSV_LABEL_MAP_TERNARY = {-1: 0, 0: 1, 1: 2}
CSV_LABEL_MAP_BINARY  = {-1: 0,        1: 1}
LABEL_NAMES_TERNARY = ["negative", "neutral", "positive"]
LABEL_NAMES_BINARY  = ["negative", "positive"]

DATA_DIR    = Path("data/processed/splits")
MODEL_DIR   = Path("models/lr")
RESULT_DIR  = Path("results/lr")
ANALYSIS    = RESULT_DIR / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

SVM_RESULTS = Path("results/svm/metrics.json")

TOP_N_FEATURES = 15


def get_label_config(aspect: str):
    if aspect in TERNARY_ASPECTS:
        return CSV_LABEL_MAP_TERNARY, LABEL_NAMES_TERNARY
    return CSV_LABEL_MAP_BINARY, LABEL_NAMES_BINARY


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_test(aspect: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "test_flat.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    sub = df[df["aspect"] == aspect].dropna(subset=["sentiment_label", "review_clean"]).copy()
    sub = sub[sub["review_clean"].astype(str).str.strip() != ""]
    sub["sentiment_label"] = sub["sentiment_label"].astype(float).astype(int)

    csv_label_map, _ = get_label_config(aspect)
    sub = sub[sub["sentiment_label"].isin(csv_label_map.keys())]
    return sub.reset_index(drop=True)


def load_pipeline(aspect: str):
    return joblib.load(MODEL_DIR / f"{aspect}_lr.pkl")


def predict_safe(pipe, sub: pd.DataFrame, with_proba: bool = False):
    """Pass data via numpy object array (avoid pyarrow ChunkedArray issues)."""
    X = np.asarray(sub["review_clean"].astype(str).tolist(), dtype=object)
    y_pred = pipe.predict(X)
    if with_proba:
        proba = pipe.predict_proba(X)
        return y_pred, proba
    return y_pred


# ─────────────────────────────────────────────
# 1. COMBINED CONFUSION MATRIX
# ─────────────────────────────────────────────
def plot_combined_confusion():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, aspect in enumerate(ASPECTS):
        sub = load_test(aspect)
        if len(sub) == 0:
            axes[i].axis("off")
            continue

        csv_label_map, label_names = get_label_config(aspect)
        pipe = load_pipeline(aspect)

        y_true = sub["sentiment_label"].map(csv_label_map).astype(int).to_numpy()
        y_pred = predict_safe(pipe, sub)

        present_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        present_names  = [label_names[l] for l in present_labels]

        cm = confusion_matrix(y_true, y_pred, labels=present_labels)
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="Purples",
            xticklabels=present_names,
            yticklabels=present_names,
            cbar=False, ax=axes[i],
        )
        task = "binary" if aspect in BINARY_ASPECTS else "ternary"
        axes[i].set_title(f"{aspect} ({task})", fontsize=11)
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("True")

    for j in range(len(ASPECTS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Logistic Regression — Confusion Matrices (Test Set)", fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(ANALYSIS / "combined_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ combined_confusion_matrix.png")


# ─────────────────────────────────────────────
# 2. COEFFICIENT ANALYSIS
# ─────────────────────────────────────────────
def analyze_coefficients():
    """
    Binary aspek: lr.coef_ shape (1, n_features) — interpretasi tunggal:
      positif coef → mendukung positive ; negatif coef → mendukung negative
    Ternary aspek: lr.coef_ shape (3, n_features) — one-vs-rest per kelas.
    """
    for aspect in ASPECTS:
        try:
            pipe = load_pipeline(aspect)
        except FileNotFoundError:
            print(f"  ⚠ {aspect}: model tidak ditemukan, skip.")
            continue

        tfidf = pipe.named_steps["tfidf"]
        lr    = pipe.named_steps["lr"]

        feature_names = np.array(tfidf.get_feature_names_out())
        coef = lr.coef_
        classes_in_model = lr.classes_
        _, label_names = get_label_config(aspect)

        rows = []

        if aspect in BINARY_ASPECTS:
            class_coef = coef[0]

            fig, axes = plt.subplots(1, 2, figsize=(11, 6))

            top_pos_idx = np.argsort(class_coef)[-TOP_N_FEATURES:][::-1]
            axes[0].barh(range(len(top_pos_idx))[::-1],
                         class_coef[top_pos_idx], color="#2ecc71")
            axes[0].set_yticks(range(len(top_pos_idx))[::-1])
            axes[0].set_yticklabels(feature_names[top_pos_idx], fontsize=9)
            axes[0].set_xlabel("Koefisien (+)")
            axes[0].set_title("Top kata → positive")
            axes[0].grid(axis="x", alpha=0.3)

            top_neg_idx = np.argsort(class_coef)[:TOP_N_FEATURES]
            axes[1].barh(range(len(top_neg_idx))[::-1],
                         class_coef[top_neg_idx], color="#e74c3c")
            axes[1].set_yticks(range(len(top_neg_idx))[::-1])
            axes[1].set_yticklabels(feature_names[top_neg_idx], fontsize=9)
            axes[1].set_xlabel("Koefisien (−)")
            axes[1].set_title("Top kata → negative")
            axes[1].grid(axis="x", alpha=0.3)

            for idx in top_pos_idx:
                rows.append({"aspect": aspect, "class": "positive",
                             "feature": feature_names[idx],
                             "coefficient": float(class_coef[idx])})
            for idx in top_neg_idx:
                rows.append({"aspect": aspect, "class": "negative",
                             "feature": feature_names[idx],
                             "coefficient": float(class_coef[idx])})

            fig.suptitle(f"{aspect} (binary) — top fitur per kelas", fontsize=13, y=1.02)

        else:
            fig, axes = plt.subplots(1, len(classes_in_model),
                                     figsize=(5 * len(classes_in_model), 6))
            if len(classes_in_model) == 1:
                axes = [axes]

            for idx, cls in enumerate(classes_in_model):
                cls_name = label_names[cls]
                class_coef = coef[idx]
                top_idx = np.argsort(class_coef)[-TOP_N_FEATURES:][::-1]
                color = {"positive": "#2ecc71",
                         "negative": "#e74c3c",
                         "neutral":  "#95a5a6"}[cls_name]
                axes[idx].barh(range(len(top_idx))[::-1],
                               class_coef[top_idx], color=color)
                axes[idx].set_yticks(range(len(top_idx))[::-1])
                axes[idx].set_yticklabels(feature_names[top_idx], fontsize=9)
                axes[idx].set_xlabel("Koefisien")
                axes[idx].set_title(f"Top → {cls_name}", fontsize=11)
                axes[idx].grid(axis="x", alpha=0.3)

                for i in top_idx:
                    rows.append({"aspect": aspect, "class": cls_name,
                                 "feature": feature_names[i],
                                 "coefficient": float(class_coef[i])})

            fig.suptitle(f"{aspect} (ternary) — koefisien LR per kelas",
                         fontsize=13, y=1.02)

        plt.tight_layout()
        plt.savefig(ANALYSIS / f"coefficients_{aspect}.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

        pd.DataFrame(rows).to_csv(ANALYSIS / f"coefficients_{aspect}.csv", index=False)
        task = "binary" if aspect in BINARY_ASPECTS else "ternary"
        print(f"  ✓ coefficients_{aspect}.{{png,csv}} ({task})")


# ─────────────────────────────────────────────
# 3. PER-CLASS F1
# ─────────────────────────────────────────────
def plot_per_class_f1():
    with open(RESULT_DIR / "metrics.json") as f:
        metrics = json.load(f)

    rows = []
    for aspect, m in metrics.items():
        per_class = m["test"]["per_class"]
        for cls_name, cls_metrics in per_class.items():
            rows.append({
                "aspect": aspect,
                "task_type": m.get("task_type", "?"),
                "class": cls_name,
                "f1": cls_metrics.get("f1-score", 0.0),
                "support": cls_metrics.get("support", 0),
            })

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="aspect", columns="class", values="f1")

    order = [c for c in ["negative", "neutral", "positive"] if c in pivot.columns]
    pivot = pivot[order]

    fig, ax = plt.subplots(figsize=(11, 5))
    color_map = {"negative": "#e74c3c", "neutral": "#95a5a6", "positive": "#2ecc71"}
    pivot.plot(kind="bar", ax=ax,
               color=[color_map[c] for c in order],
               edgecolor="white")
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Aspek")
    ax.set_title("Logistic Regression — Per-class F1 (Test Set)")
    ax.set_ylim(0, 1)
    ax.axhline(0.75, color="red", linestyle="--", alpha=0.4, label="Target (0.75)")
    ax.legend(title="Kelas", loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(ANALYSIS / "per_class_f1.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ per_class_f1.png")


# ─────────────────────────────────────────────
# 4. ERROR ANALYSIS
# ─────────────────────────────────────────────
def error_analysis():
    with pd.ExcelWriter(ANALYSIS / "error_analysis.xlsx", engine="openpyxl") as writer:
        summary_rows = []

        for aspect in ASPECTS:
            try:
                pipe = load_pipeline(aspect)
            except FileNotFoundError:
                continue
            sub = load_test(aspect)
            if len(sub) == 0:
                continue

            csv_label_map, label_names = get_label_config(aspect)
            inv_label = {v: label_names[v] for v in csv_label_map.values()}

            y_true = sub["sentiment_label"].map(csv_label_map).astype(int).to_numpy()
            y_pred, proba = predict_safe(pipe, sub, with_proba=True)

            sub = sub.copy()
            sub["y_true_label"] = [inv_label[v] for v in y_true]
            sub["y_pred_label"] = [inv_label[v] for v in y_pred]
            sub["max_proba"]    = proba.max(axis=1)
            sub["correct"]      = (y_true == y_pred)

            errors = sub[~sub["correct"]].copy()
            errors["error_type"] = errors.apply(
                lambda r: f"{r['y_true_label']} → {r['y_pred_label']}", axis=1
            )

            keep_cols = [c for c in [
                "review_clean", "y_true_label", "y_pred_label",
                "max_proba", "error_type",
            ] if c in errors.columns]
            errors_out = errors[keep_cols].sort_values("max_proba", ascending=False)
            errors_out.to_excel(writer, sheet_name=aspect[:31], index=False)

            polar = errors[errors["error_type"].isin(
                ["positive → negative", "negative → positive"]
            )]

            summary_rows.append({
                "aspect": aspect,
                "task_type": "binary" if aspect in BINARY_ASPECTS else "ternary",
                "n_total":      int(len(sub)),
                "n_errors":     int(len(errors)),
                "error_rate":   round(len(errors) / len(sub), 4) if len(sub) else 0,
                "polar_reversal_n": int(len(polar)),
                "polar_reversal_pct_of_errors": round(
                    len(polar) / len(errors), 4
                ) if len(errors) else 0,
            })

        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="_summary", index=False)
    print("  ✓ error_analysis.xlsx")


# ─────────────────────────────────────────────
# 5. COMPARISON DENGAN SVM
# ─────────────────────────────────────────────
def compare_with_svm():
    if not SVM_RESULTS.exists():
        print(f"  ⚠ {SVM_RESULTS} tidak ada, skip perbandingan.")
        return

    with open(RESULT_DIR / "metrics.json") as f:
        lr_metrics = json.load(f)
    with open(SVM_RESULTS) as f:
        svm_metrics = json.load(f)

    rows = []
    for aspect in ASPECTS:
        if aspect not in lr_metrics or aspect not in svm_metrics:
            continue
        rows.append({
            "aspect": aspect,
            "lr_task": lr_metrics[aspect].get("task_type", "?"),
            "svm_test_macro_f1": round(svm_metrics[aspect]["test"]["macro_f1"], 4),
            "lr_test_macro_f1":  round(lr_metrics[aspect]["test"]["macro_f1"], 4),
            "delta_lr_minus_svm": round(
                lr_metrics[aspect]["test"]["macro_f1"]
                - svm_metrics[aspect]["test"]["macro_f1"], 4
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(ANALYSIS / "svm_vs_lr_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.35
    ax.bar(x - width/2, df["svm_test_macro_f1"], width,
           label="SVM (Model 1, ternary)", color="#3498db")
    ax.bar(x + width/2, df["lr_test_macro_f1"],  width,
           label="LR (Model 2, Opsi B)", color="#9b59b6")
    ax.set_xticks(x)
    ax.set_xticklabels(df["aspect"], rotation=15, ha="right")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("Model 1 (SVM) vs Model 2 (LR) — Test Macro-F1")
    ax.axhline(0.75, color="red", linestyle="--", alpha=0.5, label="Target (0.75)")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ANALYSIS / "svm_vs_lr_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("  ✓ svm_vs_lr_comparison.{csv,png}")
    print("\n  Perbandingan SVM (ternary, pre-Opsi-B) vs LR (Opsi B):")
    print(df.to_string(index=False))
    print("\n  ⚠ CATATAN: SVM masih hasil training lama (ternary).")
    print("     Setelah SVM di-re-train dengan Opsi B, jalankan ulang script ini.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Analisis Model 2 — Logistic Regression (Opsi B)")
    print("=" * 60)

    print("\n[1/5] Combined confusion matrix…")
    plot_combined_confusion()

    print("\n[2/5] Coefficient analysis (interpretabilitas LR)…")
    analyze_coefficients()

    print("\n[3/5] Per-class F1…")
    plot_per_class_f1()

    print("\n[4/5] Error analysis…")
    error_analysis()

    print("\n[5/5] Perbandingan dengan SVM…")
    compare_with_svm()

    print("\n" + "=" * 60)
    print(f"  Selesai. Output: {ANALYSIS}/")
    print("=" * 60)


if __name__ == "__main__":
    main()