"""
Model 1 (v2): TF-IDF + SVM (RBF Kernel) + SMOTE — Opsi B (Adaptive Task Type)
COMP6885001 - Natural Language Processing
Aspect-Based Sentiment Analysis - Tokopedia Reviews

Perbedaan dengan train_svm.py (v1):
  - Aspek dengan n_train_neutral ≤ 2 (pengiriman, layanan_penjual, kemasan)
    dilatih sebagai klasifikasi BINARY (drop sampel neutral).
  - Aspek dengan n_neutral memadai (kualitas_produk, harga) tetap TERNARY.
  - Output ke folder terpisah (results/svm_v2/, models/svm_v2/) supaya hasil
    Model 1 versi original tetap utuh untuk Tabel 4.1.1.

Input : data/processed/splits/{train,val,test}_flat.csv
Output: models/svm_v2/{aspect}_svm.pkl
        results/svm_v2/metrics.json
        results/svm_v2/confusion_matrices/
        results/svm_v2/summary.csv
"""

import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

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

# Task type per aspek (Opsi B) — konsisten dengan train_lr.py
TERNARY_ASPECTS = {"kualitas_produk", "harga"}
BINARY_ASPECTS  = {"pengiriman", "layanan_penjual", "kemasan"}

# Label spaces berbeda untuk binary vs ternary
# Label CSV mentah: -1 = negative, 0 = neutral, 1 = positive
# Untuk SVM kita pertahankan format CSV mentah (-1/0/1 untuk ternary,
# -1/1 untuk binary) — konsisten dengan train_svm.py v1.
LABEL_NAMES_TERNARY = ["negative", "neutral", "positive"]
LABEL_NAMES_BINARY  = ["negative", "positive"]
LABEL_INT_TERNARY   = [-1, 0, 1]
LABEL_INT_BINARY    = [-1, 1]


def get_label_config(aspect: str):
    """Return (label_int_order, label_names) untuk aspek tertentu."""
    if aspect in TERNARY_ASPECTS:
        return LABEL_INT_TERNARY, LABEL_NAMES_TERNARY
    return LABEL_INT_BINARY, LABEL_NAMES_BINARY


USE_AUGMENTED = False  # set True untuk pakai splits_augmented/ (pseudo-labeled)
DATA_DIR   = Path("data/processed/splits_augmented" if USE_AUGMENTED else "data/processed/splits")
MODEL_DIR  = Path("models/svm_v2")          # ← berbeda dengan v1
RESULT_DIR = Path("results/svm_v2")         # ← berbeda dengan v1
CM_DIR     = RESULT_DIR / "confusion_matrices"

for d in [MODEL_DIR, RESULT_DIR, CM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# HYPERPARAMETER GRID (identik dengan v1)
# ─────────────────────────────────────────────
PARAM_GRID = {
    "tfidf__max_features": [20000, 40000],
    "tfidf__ngram_range" : [(1, 1), (1, 2)],
    "tfidf__min_df"      : [1, 2],
    "svm__C"             : [0.1, 1, 10, 100],
    "svm__gamma"         : ["scale", "auto"],
}


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
def load_split(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split}_flat.csv"
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    text_col = "review_clean" if "review_clean" in df.columns else "review_original"
    df["_text"] = df[text_col].fillna("").astype(str)
    return df


def get_aspect_data(df: pd.DataFrame, aspect: str):
    """
    Filter baris untuk satu aspek. Untuk aspek BINARY, drop sampel neutral (label=0).
    Return: (X: pd.Series, y: pd.Series) dengan integer label.
    """
    mask = df["aspect"] == aspect
    subset = df[mask].copy()
    if len(subset) == 0:
        raise ValueError(f"Tidak ada data untuk aspek '{aspect}'")

    if "sentiment_label" in subset.columns:
        y = subset["sentiment_label"].astype(float)
    else:
        raise ValueError(f"Kolom 'sentiment_label' tidak ditemukan.")

    # Drop NaN
    valid = y.notna()
    subset = subset.loc[valid].copy()
    y = y[valid].astype(int)

    # Untuk binary aspek, drop sampel neutral
    if aspect in BINARY_ASPECTS:
        before = len(y)
        keep_mask = y != 0
        subset = subset.loc[keep_mask].copy()
        y = y[keep_mask]
        n_dropped = before - len(y)
        if n_dropped > 0:
            print(f"    → drop {n_dropped} sampel neutral (binary task).")

    X = subset["_text"].reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y


# ─────────────────────────────────────────────
# EVALUATION (sama dengan v1: present_labels dynamic)
# ─────────────────────────────────────────────
def plot_confusion_matrix(cm, label_names, aspect: str, split: str, task: str):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"SVM v2 — {aspect} ({split}, {task})")
    plt.tight_layout()
    path = CM_DIR / f"{aspect}_{split}_cm.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def evaluate(model, X: pd.Series, y_true: pd.Series, aspect: str, split: str) -> dict:
    label_int_order, label_names_all = get_label_config(aspect)
    task = "binary" if aspect in BINARY_ASPECTS else "ternary"

    y_pred = model.predict(X)

    # Dynamic present_labels — konsisten dengan v1
    present_labels = sorted(set(y_true.unique().tolist()) | set(np.unique(y_pred).tolist()))
    # Map ke nama, hanya untuk label yang valid di config aspek
    present_names = []
    for l in present_labels:
        if l in label_int_order:
            present_names.append(label_names_all[label_int_order.index(l)])
        else:
            present_names.append(f"unk_{l}")

    macro_f1  = f1_score(y_true, y_pred, average="macro", labels=present_labels, zero_division=0)
    micro_f1  = f1_score(y_true, y_pred, average="micro", labels=present_labels, zero_division=0)
    macro_pre = precision_score(y_true, y_pred, average="macro", labels=present_labels, zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", labels=present_labels, zero_division=0)

    report = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    cm_path = plot_confusion_matrix(cm, present_names, aspect, split, task)

    return {
        "macro_f1"        : round(macro_f1, 4),
        "micro_f1"        : round(micro_f1, 4),
        "macro_precision" : round(macro_pre, 4),
        "macro_recall"    : round(macro_rec, 4),
        "per_class"       : {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall"   : round(report[name]["recall"],    4),
                "f1"       : round(report[name]["f1-score"],  4),
                "support"  : int(report[name]["support"]),
            }
            for name in present_names if name in report
        },
        "confusion_matrix": cm.tolist(),
        "cm_plot"         : cm_path,
        "n_samples"       : int(len(y_true)),
        "present_classes" : present_names,
    }


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def train_aspect(aspect: str, train_df, val_df, test_df) -> dict:
    task = "binary" if aspect in BINARY_ASPECTS else "ternary"
    label_int_order, label_names_all = get_label_config(aspect)

    print(f"\n{'='*60}")
    print(f"  Aspek: {aspect.upper()}  ({task})")
    print(f"{'='*60}")

    try:
        X_train, y_train = get_aspect_data(train_df, aspect)
        X_val,   y_val   = get_aspect_data(val_df,   aspect)
        X_test,  y_test  = get_aspect_data(test_df,  aspect)
    except ValueError as e:
        print(f"  [SKIP] {e}")
        return {}

    print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    vc = pd.Series(y_train).value_counts().sort_index()
    train_dist = {
        label_names_all[label_int_order.index(k)]: int(v)
        for k, v in vc.items() if k in label_int_order
    }
    print(f"  Distribusi train: {train_dist}")

    if y_train.nunique() < 2:
        print(f"  [SKIP] Hanya {y_train.nunique()} kelas — tidak bisa dilatih.")
        return {}

    # SMOTE k_neighbors adaptif
    min_count = int(pd.Series(y_train.values).value_counts().min())
    k_neighbors = max(1, min(5, min_count - 1))
    print(f"  SMOTE k_neighbors={k_neighbors}")

    # SMOTE pre-pipeline (sama seperti v1)
    tfidf_smote = TfidfVectorizer(
        analyzer="word", sublinear_tf=True,
        max_features=40000, ngram_range=(1, 2), min_df=1
    )
    X_train_tfidf = tfidf_smote.fit_transform(X_train)

    smote_applied = False
    try:
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_res, y_train_res = smote.fit_resample(X_train_tfidf, y_train.values)
        print(f"  Setelah SMOTE: {X_train_res.shape[0]} sampel")
        smote_applied = True
    except Exception as e:
        print(f"  [WARN] SMOTE gagal ({e}), lanjut tanpa SMOTE.")

    # Grid Search pakai train+val pool
    X_cv = pd.concat([X_train.reset_index(drop=True),
                      X_val.reset_index(drop=True)], ignore_index=True)
    y_cv = np.concatenate([y_train.values, y_val.values])

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", sublinear_tf=True)),
        ("svm",   SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=42,
            probability=True
        )),
    ])

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    print("  Menjalankan GridSearchCV (harap tunggu)...")
    t0 = time.time()
    gs = GridSearchCV(
        pipeline, PARAM_GRID,
        cv=cv, scoring="f1_macro",
        n_jobs=-1, refit=True, verbose=0,
        error_score=0.0
    )
    gs.fit(X_cv, y_cv)
    elapsed = time.time() - t0

    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV F1  : {gs.best_score_:.4f}  ({elapsed:.1f}s)")

    best_model = gs.best_estimator_

    val_metrics  = evaluate(best_model, X_val,  y_val,  aspect, "val")
    test_metrics = evaluate(best_model, X_test, y_test, aspect, "test")

    print(f"  Val  macro F1 : {val_metrics['macro_f1']}")
    print(f"  Test macro F1 : {test_metrics['macro_f1']}")

    model_path = MODEL_DIR / f"{aspect}_svm.pkl"
    joblib.dump(best_model, model_path)
    print(f"  Model disimpan → {model_path}")

    return {
        "aspect"        : aspect,
        "task_type"     : task,
        "best_params"   : gs.best_params_,
        "best_cv_f1"    : round(gs.best_score_, 4),
        "smote_applied" : smote_applied,
        "n_train"       : int(len(X_train)),
        "n_val"         : int(len(X_val)),
        "n_test"        : int(len(X_test)),
        "train_distribution": train_dist,
        "val"           : val_metrics,
        "test"          : test_metrics,
        "grid_search_seconds": round(elapsed, 1),
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("="*60)
    print("  Model 1 v2 (Opsi B): TF-IDF + SVM (RBF)")
    print("="*60)
    print("Memuat data split...")
    train_df = load_split("train")
    val_df   = load_split("val")
    test_df  = load_split("test")
    print(f"Train: {len(train_df)} baris  |  Val: {len(val_df)}  |  Test: {len(test_df)}")

    all_results = {}
    for aspect in ASPECTS:
        result = train_aspect(aspect, train_df, val_df, test_df)
        if result:
            all_results[aspect] = result

    # Summary
    print(f"\n{'='*60}")
    print("  RINGKASAN — Test Metrics per Aspek (Opsi B)")
    print(f"{'='*60}")

    rows = []
    for asp, res in all_results.items():
        m = res["test"]
        rows.append({
            "Aspek"           : asp,
            "Task"            : res["task_type"],
            "n_test"          : m["n_samples"],
            "Macro F1"        : m["macro_f1"],
            "Micro F1"        : m["micro_f1"],
            "Macro Precision" : m["macro_precision"],
            "Macro Recall"    : m["macro_recall"],
        })

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))

    avg_macro = summary_df["Macro F1"].mean()
    avg_micro = summary_df["Micro F1"].mean()
    avg_prec  = summary_df["Macro Precision"].mean()
    avg_rec   = summary_df["Macro Recall"].mean()

    print(f"\n  Rata-rata test macro F1   : {avg_macro:.4f}  (target ≥ 0.75)")
    print(f"  Rata-rata test micro F1   : {avg_micro:.4f}")
    print(f"  Rata-rata macro Precision : {avg_prec:.4f}")
    print(f"  Rata-rata macro Recall    : {avg_rec:.4f}")
    print(f"  Status: {'✅ TERCAPAI' if avg_macro >= 0.75 else '⚠️  BELUM TERCAPAI'}")

    # Breakdown per task type
    for task in ["ternary", "binary"]:
        sub = summary_df[summary_df["Task"] == task]
        if len(sub):
            print(f"  Rata-rata {task:7s} ({len(sub)} aspek): Macro F1 = {sub['Macro F1'].mean():.4f}")

    # Save
    metrics_path = RESULT_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nMetrik lengkap → {metrics_path}")

    summary_path = RESULT_DIR / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Ringkasan CSV  → {summary_path}")

    # Baris siap-paste untuk Tabel 4.1
    print(f"\n{'─'*60}")
    print(f"  Baris untuk Tabel 4.1 (Model 1 v2 — SVM Opsi B):")
    print(f"    | {avg_macro:.4f} | {avg_micro:.4f} | {avg_prec:.4f} | {avg_rec:.4f} | {avg_micro:.4f} |")
    print(f"{'─'*60}")


if __name__ == "__main__":
    main()
