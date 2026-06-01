"""
Analisis Model 1 v2: TF-IDF + SVM (Opsi B — adaptive task type)
COMP6885001 - Aspect-Based Sentiment Analysis

Output: results/svm_v2/analysis/
    ├── combined_confusion_matrix.png
    ├── feature_importance_{aspect}.{png,csv}    ← TF-IDF mean per kelas
    ├── error_analysis.xlsx
    ├── per_class_f1.png
    └── three_way_comparison.{csv,png}           ← SVM v1 vs SVM v2 vs LR

Catatan:
  SVM dengan kernel RBF tidak memiliki coef_ langsung seperti LR (kernel non-linear).
  Sebagai pengganti, kami menggunakan TF-IDF mean score per kelas sebagai proxy
  untuk feature importance. Pendekatan ini menunjukkan kata-kata yang paling
  diskriminatif berdasarkan rata-rata TF-IDF di setiap kelas, bukan kontribusi
  langsung ke decision boundary SVM. Untuk interpretasi koefisien yang lebih
  tepat secara matematis, gunakan analyze_lr.py (Model 2).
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
# CONFIG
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

LABEL_NAMES_TERNARY = ["negative", "neutral", "positive"]
LABEL_NAMES_BINARY  = ["negative", "positive"]
LABEL_INT_TERNARY   = [-1, 0, 1]
LABEL_INT_BINARY    = [-1, 1]

DATA_DIR    = Path("data/processed/splits")
MODEL_DIR   = Path("models/svm_v2")
RESULT_DIR  = Path("results/svm_v2")
ANALYSIS    = RESULT_DIR / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

LR_RESULTS    = Path("results/lr/metrics.json")
SVM_V1_RESULTS = Path("results/svm/metrics.json")

TOP_N_FEATURES = 15


def get_label_config(aspect: str):
    if aspect in TERNARY_ASPECTS:
        return LABEL_INT_TERNARY, LABEL_NAMES_TERNARY
    return LABEL_INT_BINARY, LABEL_NAMES_BINARY


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_test(aspect: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "test_flat.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    text_col = "review_clean" if "review_clean" in df.columns else "review_original"
    df["_text"] = df[text_col].fillna("").astype(str)

    sub = df[df["aspect"] == aspect].copy()
    sub = sub.dropna(subset=["sentiment_label", "_text"])
    sub = sub[sub["_text"].str.strip() != ""]
    sub["sentiment_label"] = sub["sentiment_label"].astype(float).astype(int)

    # Untuk binary aspek, drop neutral
    if aspect in BINARY_ASPECTS:
        sub = sub[sub["sentiment_label"] != 0]

    return sub.reset_index(drop=True)


def load_train(aspect: str) -> pd.DataFrame:
    """Untuk feature importance, kita pakai train set (sama dengan training)."""
    df = pd.read_csv(DATA_DIR / "train_flat.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    text_col = "review_clean" if "review_clean" in df.columns else "review_original"
    df["_text"] = df[text_col].fillna("").astype(str)

    sub = df[df["aspect"] == aspect].copy()
    sub = sub.dropna(subset=["sentiment_label", "_text"])
    sub = sub[sub["_text"].str.strip() != ""]
    sub["sentiment_label"] = sub["sentiment_label"].astype(float).astype(int)

    if aspect in BINARY_ASPECTS:
        sub = sub[sub["sentiment_label"] != 0]

    return sub.reset_index(drop=True)


def load_pipeline(aspect: str):
    return joblib.load(MODEL_DIR / f"{aspect}_svm.pkl")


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

        label_int_order, label_names_all = get_label_config(aspect)
        pipe = load_pipeline(aspect)

        X = sub["_text"].values
        y_true = sub["sentiment_label"].values
        y_pred = pipe.predict(X)

        present_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        present_names = [
            label_names_all[label_int_order.index(l)] if l in label_int_order
            else f"unk_{l}"
            for l in present_labels
        ]

        cm = confusion_matrix(y_true, y_pred, labels=present_labels)
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="Blues",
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

    fig.suptitle("SVM v2 (Opsi B) — Confusion Matrices (Test Set)", fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(ANALYSIS / "combined_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ combined_confusion_matrix.png")


# ─────────────────────────────────────────────
# 2. FEATURE IMPORTANCE (TF-IDF mean per class)
# ─────────────────────────────────────────────
def analyze_feature_importance():
    """
    SVM RBF tidak punya coef_ langsung. Pendekatan proxy:
    Hitung mean TF-IDF score per fitur untuk setiap kelas pada train set.
    Top fitur per kelas = kata-kata yang paling sering muncul (relatif)
    pada dokumen kelas tersebut.

    Ini BUKAN coefficient interpretation yang exact, tetapi memberikan
    gambaran kata-kata yang menjadi sinyal untuk masing-masing kelas.
    """
    for aspect in ASPECTS:
        try:
            pipe = load_pipeline(aspect)
        except FileNotFoundError:
            print(f"  ⚠ {aspect}: model tidak ditemukan, skip.")
            continue

        tfidf = pipe.named_steps["tfidf"]
        train_sub = load_train(aspect)
        if len(train_sub) == 0:
            continue

        label_int_order, label_names_all = get_label_config(aspect)

        # Re-vectorize train data dengan TF-IDF yang sudah fit di pipeline
        X_train_tfidf = tfidf.transform(train_sub["_text"].values)
        y_train = train_sub["sentiment_label"].values
        feature_names = np.array(tfidf.get_feature_names_out())

        # Hitung mean TF-IDF per kelas
        classes_present = sorted(np.unique(y_train).tolist())

        rows = []
        n_classes = len(classes_present)
        fig, axes = plt.subplots(1, n_classes,
                                 figsize=(5 * n_classes, 6))
        if n_classes == 1:
            axes = [axes]

        for idx, cls in enumerate(classes_present):
            cls_name = label_names_all[label_int_order.index(cls)]
            mask = y_train == cls
            if mask.sum() == 0:
                continue
            mean_tfidf = np.asarray(X_train_tfidf[mask].mean(axis=0)).flatten()

            top_idx = np.argsort(mean_tfidf)[-TOP_N_FEATURES:][::-1]
            top_features = feature_names[top_idx]
            top_scores   = mean_tfidf[top_idx]

            color = {"positive": "#2ecc71",
                     "negative": "#e74c3c",
                     "neutral":  "#95a5a6"}[cls_name]
            axes[idx].barh(range(len(top_features))[::-1], top_scores, color=color)
            axes[idx].set_yticks(range(len(top_features))[::-1])
            axes[idx].set_yticklabels(top_features, fontsize=9)
            axes[idx].set_xlabel("Mean TF-IDF")
            axes[idx].set_title(f"Top → {cls_name}", fontsize=11)
            axes[idx].grid(axis="x", alpha=0.3)

            for feat, score in zip(top_features, top_scores):
                rows.append({
                    "aspect": aspect,
                    "class": cls_name,
                    "feature": feat,
                    "mean_tfidf": float(score),
                })

        task = "binary" if aspect in BINARY_ASPECTS else "ternary"
        fig.suptitle(f"{aspect} ({task}) — Top fitur per kelas (mean TF-IDF)",
                     fontsize=13, y=1.02)
        plt.tight_layout()
        plt.savefig(ANALYSIS / f"feature_importance_{aspect}.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

        pd.DataFrame(rows).to_csv(
            ANALYSIS / f"feature_importance_{aspect}.csv", index=False
        )
        print(f"  ✓ feature_importance_{aspect}.{{png,csv}} ({task})")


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
                "f1": cls_metrics.get("f1", 0.0),  # note: key di SVM = 'f1' bukan 'f1-score'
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
    ax.set_title("SVM v2 (Opsi B) — Per-class F1 (Test Set)")
    ax.set_ylim(0, 1.05)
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

            label_int_order, label_names_all = get_label_config(aspect)
            inv_label = {v: label_names_all[label_int_order.index(v)] for v in label_int_order}

            X = sub["_text"].values
            y_true = sub["sentiment_label"].values
            y_pred = pipe.predict(X)
            # SVC dengan probability=True punya predict_proba
            try:
                proba = pipe.predict_proba(X)
                max_proba = proba.max(axis=1)
            except Exception:
                max_proba = np.full(len(y_pred), np.nan)

            sub = sub.copy()
            sub["y_true_label"] = [inv_label.get(int(v), f"unk_{v}") for v in y_true]
            sub["y_pred_label"] = [inv_label.get(int(v), f"unk_{v}") for v in y_pred]
            sub["max_proba"]    = max_proba
            sub["correct"]      = (y_true == y_pred)

            errors = sub[~sub["correct"]].copy()
            errors["error_type"] = errors.apply(
                lambda r: f"{r['y_true_label']} → {r['y_pred_label']}", axis=1
            )

            keep_cols = [c for c in [
                "_text", "y_true_label", "y_pred_label",
                "max_proba", "error_type",
            ] if c in errors.columns]
            errors_out = errors[keep_cols].rename(columns={"_text": "review_clean"})
            errors_out = errors_out.sort_values("max_proba", ascending=False)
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
# 5. THREE-WAY COMPARISON: SVM v1 vs SVM v2 vs LR
# ─────────────────────────────────────────────
def three_way_comparison():
    if not LR_RESULTS.exists():
        print(f"  ⚠ {LR_RESULTS} tidak ada, skip 3-way comparison.")
        return
    if not SVM_V1_RESULTS.exists():
        print(f"  ⚠ {SVM_V1_RESULTS} tidak ada, skip 3-way comparison.")
        return

    with open(RESULT_DIR / "metrics.json") as f:
        svm_v2_metrics = json.load(f)
    with open(SVM_V1_RESULTS) as f:
        svm_v1_metrics = json.load(f)
    with open(LR_RESULTS) as f:
        lr_metrics = json.load(f)

    rows = []
    for aspect in ASPECTS:
        if aspect not in svm_v2_metrics:
            continue
        rows.append({
            "aspect":         aspect,
            "task":           svm_v2_metrics[aspect].get("task_type", "?"),
            "svm_v1 (ternary)": round(svm_v1_metrics[aspect]["test"]["macro_f1"], 4)
                                if aspect in svm_v1_metrics else None,
            "svm_v2 (adaptive)": round(svm_v2_metrics[aspect]["test"]["macro_f1"], 4),
            "lr (adaptive)":   round(lr_metrics[aspect]["test"]["macro_f1"], 4)
                                if aspect in lr_metrics else None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(ANALYSIS / "three_way_comparison.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df))
    width = 0.27
    ax.bar(x - width, df["svm_v1 (ternary)"],   width,
           label="SVM v1 (ternary, sesuai proposal)", color="#95a5a6")
    ax.bar(x,         df["svm_v2 (adaptive)"],  width,
           label="SVM v2 (adaptive, Opsi B)",   color="#3498db")
    ax.bar(x + width, df["lr (adaptive)"],      width,
           label="LR (adaptive, Opsi B)",        color="#9b59b6")
    ax.set_xticks(x)
    ax.set_xticklabels(df["aspect"], rotation=15, ha="right")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("3-way Comparison: SVM v1 vs SVM v2 vs LR per Aspek")
    ax.axhline(0.75, color="red", linestyle="--", alpha=0.5, label="Target (0.75)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ANALYSIS / "three_way_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("  ✓ three_way_comparison.{csv,png}")
    print("\n  Tabel perbandingan 3-way:")
    print(df.to_string(index=False))


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Analisis Model 1 v2 — SVM (Opsi B)")
    print("=" * 60)

    print("\n[1/5] Combined confusion matrix…")
    plot_combined_confusion()

    print("\n[2/5] Feature importance (mean TF-IDF per kelas)…")
    analyze_feature_importance()

    print("\n[3/5] Per-class F1…")
    plot_per_class_f1()

    print("\n[4/5] Error analysis…")
    error_analysis()

    print("\n[5/5] 3-way comparison (SVM v1 vs SVM v2 vs LR)…")
    three_way_comparison()

    print("\n" + "=" * 60)
    print(f"  Selesai. Output: {ANALYSIS}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
