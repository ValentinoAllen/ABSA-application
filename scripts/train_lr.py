"""
Model 2: TF-IDF + Logistic Regression (L2 Regularization) + SMOTE
COMP6885001 - Natural Language Processing
Aspect-Based Sentiment Analysis - Shopee/Tokopedia Reviews

Input : data/processed/splits/{train,val,test}_flat.csv
Output: models/lr/{aspect}_lr.pkl
        results/lr/metrics.json
        results/lr/summary.csv
        results/lr/confusion_matrices/

Note:
  Logistic Regression dipilih sebagai pembanding Model 1 (SVM RBF) karena
  koefisien modelnya dapat langsung dikaitkan dengan bobot fitur kata
  tertentu (interpretabilitas). Regularisasi L2 diterapkan untuk
  menghindari overfitting pada fitur TF-IDF yang jarang.
"""

import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
USE_AUGMENTED = True
ASPECTS = [
    "kualitas_produk",
    "harga",
    "pengiriman",
    "layanan_penjual",
    "kemasan",
]

# Task type per aspek — keputusan Opsi B:
# Ternary (3 kelas) untuk aspek dengan n_train_neutral memadai (≥ 8).
# Binary (pos vs neg) untuk aspek dengan neutral nyaris tidak muncul (≤ 2).
# Justifikasi metodologis: kelas neutral di pengiriman/layanan/kemasan adalah
# struktural — sangat jarang di domain e-commerce, mengikuti praktik di
# Wulandari et al. (2023).
TERNARY_ASPECTS = {"kualitas_produk", "harga"}
BINARY_ASPECTS  = {"pengiriman", "layanan_penjual", "kemasan"}

# CSV menyimpan label sebagai integer: -1=negative, 0=neutral, 1=positive
# Encoded label space berbeda untuk ternary vs binary:
#   Ternary: {-1 → 0, 0 → 1, 1 → 2}      (negative, neutral, positive)
#   Binary:  {-1 → 0, 1 → 1}              (negative, positive) — drop 0
CSV_LABEL_MAP_TERNARY = {-1: 0, 0: 1, 1: 2}
CSV_LABEL_MAP_BINARY  = {-1: 0,        1: 1}

LABEL_NAMES_TERNARY = ["negative", "neutral", "positive"]
LABEL_NAMES_BINARY  = ["negative", "positive"]


def get_label_config(aspect: str):
    """Return (csv_to_encoded_map, encoded_to_name_list) untuk aspek tertentu."""
    if aspect in TERNARY_ASPECTS:
        return CSV_LABEL_MAP_TERNARY, LABEL_NAMES_TERNARY
    elif aspect in BINARY_ASPECTS:
        return CSV_LABEL_MAP_BINARY, LABEL_NAMES_BINARY
    else:
        raise ValueError(f"Aspek '{aspect}' tidak terdaftar di TERNARY/BINARY.")


USE_AUGMENTED = True  # set True untuk pakai splits_augmented/ (pseudo-labeled)
DATA_DIR   = Path("data/processed/splits_augmented" if USE_AUGMENTED else "data/processed/splits")
MODEL_DIR  = Path("models/lr")
RESULT_DIR = Path("results/lr")
CM_DIR     = RESULT_DIR / "confusion_matrices"

for d in [MODEL_DIR, RESULT_DIR, CM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ─────────────────────────────────────────────
# HYPERPARAMETER GRID
# ─────────────────────────────────────────────
# Penalty di-fix L2 sesuai proposal. C = inverse of regularization strength.
# saga solver dipilih karena mendukung L1/L2/elasticnet dan multinomial,
# kita pakai lbfgs untuk L2 (lebih cepat untuk dataset ukuran kita).
PARAM_GRID = {
    "tfidf__max_features": [20000, 40000],
    "tfidf__ngram_range":  [(1, 1), (1, 2)],
    "tfidf__min_df":       [1, 2],
    "lr__C":               [0.01, 0.1, 1.0, 10.0],
}

LR_BASE_PARAMS = dict(
    penalty="l2",
    solver="lbfgs",
    max_iter=2000,
    class_weight="balanced",
    # multi_class param dihapus — sejak sklearn 1.5+, LR otomatis multinomial
    # untuk masalah multiclass dengan solver lbfgs.
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_split(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split}_flat.csv"
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    return df


def get_aspect_subset(df: pd.DataFrame, aspect: str) -> pd.DataFrame:
    """Filter rows for a specific aspect, drop NaN/empty/unknown labels.

    Untuk aspek binary, juga drop sampel neutral (label CSV = 0).
    """
    sub = df[df["aspect"] == aspect].copy()
    sub = sub.dropna(subset=["sentiment_label", "review_clean"])
    sub = sub[sub["review_clean"].astype(str).str.strip() != ""]

    # Cast label ke int
    sub["sentiment_label"] = sub["sentiment_label"].astype(float).astype(int)

    csv_label_map, _ = get_label_config(aspect)
    known = set(csv_label_map.keys())

    # Filter: drop label tidak dikenal (untuk binary aspek, otomatis drop 0/neutral)
    unknown_mask = ~sub["sentiment_label"].isin(known)
    if unknown_mask.any():
        unknown_vals = sub.loc[unknown_mask, "sentiment_label"].value_counts().to_dict()
        if aspect in BINARY_ASPECTS and 0 in unknown_vals:
            # Ini expected — kita memang drop neutral untuk binary
            n_neutral = unknown_vals.pop(0)
            print(f"  → {aspect} (binary): drop {n_neutral} sampel neutral.")
        if unknown_vals:
            print(f"  ⚠ Label tidak dikenal di {aspect}: {unknown_vals} — di-drop.")
        sub = sub[~unknown_mask]

    return sub.reset_index(drop=True)


def adaptive_smote(y: np.ndarray) -> SMOTE | None:
    """
    Return SMOTE with k_neighbors auto-adjusted to the smallest class size.
    Returns None if any class has < 2 samples (SMOTE can't handle that).
    """
    counts = np.bincount(y)
    min_count = counts[counts > 0].min()
    if min_count < 2:
        return None
    k = min(5, int(min_count) - 1)
    return SMOTE(random_state=RANDOM_STATE, k_neighbors=k)


def build_pipeline(use_smote: bool) -> ImbPipeline:
    steps = [
        ("tfidf", TfidfVectorizer(
            lowercase=False,            # already lowercased in preprocessing
            sublinear_tf=True,
            strip_accents=None,
        )),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)))
    steps.append(("lr", LogisticRegression(**LR_BASE_PARAMS)))
    return ImbPipeline(steps)


def evaluate(y_true, y_pred, label_names: list) -> dict:
    """
    Evaluation dengan dynamic `present_labels`. Aspek binary punya
    label_names=["negative","positive"], aspek ternary punya 3 nama.

    Catatan: present_labels diambil dari y_true ∪ y_pred (set gabungan)
    supaya kalau model memprediksi kelas tertentu tapi tidak ada di y_true,
    tetap muncul di confusion matrix. Untuk task binary ini biasanya tidak
    relevan (model cuma punya 2 kelas), tapi defensive.
    """
    present_labels = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    present_names = [label_names[l] for l in present_labels]

    report = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "macro_f1":    f1_score(y_true, y_pred, average="macro",    labels=present_labels, zero_division=0),
        "micro_f1":    f1_score(y_true, y_pred, average="micro",    labels=present_labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=present_labels, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=present_labels, zero_division=0),
        "macro_recall":    recall_score(y_true, y_pred, average="macro", labels=present_labels, zero_division=0),
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall":    round(report[name]["recall"],    4),
                "f1-score":  round(report[name]["f1-score"],  4),
                "support":   int(report[name]["support"]),
            }
            for name in present_names if name in report
        },
        "present_classes": present_names,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=present_labels).tolist(),
    }


def plot_confusion(y_true, y_pred, aspect: str, split_name: str, label_names: list) -> None:
    present_labels = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    present_names  = [label_names[l] for l in present_labels]
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues",
        xticklabels=present_names,
        yticklabels=present_names,
        cbar=False, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    task = "binary" if aspect in BINARY_ASPECTS else "ternary"
    ax.set_title(f"LR — {aspect} ({split_name}, {task})")
    plt.tight_layout()
    plt.savefig(CM_DIR / f"{aspect}_{split_name}.png", dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
def train_one_aspect(aspect: str, train_df, val_df, test_df) -> dict:
    print(f"\n{'─' * 60}")
    print(f"  ASPEK: {aspect}")
    print(f"{'─' * 60}")

    train_sub = get_aspect_subset(train_df, aspect)
    val_sub   = get_aspect_subset(val_df,   aspect)
    test_sub  = get_aspect_subset(test_df,  aspect)

    print(f"  Train: {len(train_sub):>4}  |  Val: {len(val_sub):>4}  |  Test: {len(test_sub):>4}")

    if len(train_sub) == 0 or len(test_sub) == 0:
        print(f"  ⚠ Aspek {aspect} kosong, skip.")
        return None

    # Get label config sesuai task type (binary atau ternary)
    csv_label_map, label_names = get_label_config(aspect)
    task_type = "binary" if aspect in BINARY_ASPECTS else "ternary"
    print(f"  Task type: {task_type} ({len(label_names)} kelas)")

    # Encode labels
    y_train = train_sub["sentiment_label"].map(csv_label_map).astype(int).to_numpy()
    y_val   = val_sub["sentiment_label"].map(csv_label_map).astype(int).to_numpy()
    y_test  = test_sub["sentiment_label"].map(csv_label_map).astype(int).to_numpy()

    # Cast to plain numpy object array (avoid pyarrow ChunkedArray issues with sklearn CV)
    X_train = np.asarray(train_sub["review_clean"].astype(str).tolist(), dtype=object)
    X_val   = np.asarray(val_sub["review_clean"].astype(str).tolist(),   dtype=object)
    X_test  = np.asarray(test_sub["review_clean"].astype(str).tolist(),  dtype=object)

    # Class distribution
    train_dist = {label_names[k]: int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    print(f"  Train dist: {train_dist}")

    # Decide whether SMOTE is feasible
    smote_obj = adaptive_smote(y_train)
    use_smote = smote_obj is not None

    pipeline = build_pipeline(use_smote=use_smote)
    if use_smote:
        # update SMOTE k_neighbors based on data
        pipeline.set_params(smote=smote_obj)
    else:
        print(f"  ⚠ SMOTE dilewati untuk {aspect} (kelas terlalu kecil).")

    # Grid search on train (CV)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        pipeline,
        PARAM_GRID,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    t0 = time.time()
    grid.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"  Grid search selesai dalam {elapsed:.1f}s")
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV macro-F1: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    # Evaluation
    val_metrics  = evaluate(y_val,  best_model.predict(X_val),  label_names)
    test_metrics = evaluate(y_test, best_model.predict(X_test), label_names)

    print(f"  Val  macro-F1: {val_metrics['macro_f1']:.4f}")
    print(f"  Test macro-F1: {test_metrics['macro_f1']:.4f}")

    # Confusion matrices
    plot_confusion(y_val,  best_model.predict(X_val),  aspect, "val",  label_names)
    plot_confusion(y_test, best_model.predict(X_test), aspect, "test", label_names)

    # Save model
    model_path = MODEL_DIR / f"{aspect}_lr.pkl"
    joblib.dump(best_model, model_path)
    print(f"  Model disimpan: {model_path}")

    return {
        "aspect": aspect,
        "task_type": task_type,
        "n_train": int(len(train_sub)),
        "n_val":   int(len(val_sub)),
        "n_test":  int(len(test_sub)),
        "train_distribution": train_dist,
        "best_params": grid.best_params_,
        "best_cv_macro_f1": float(grid.best_score_),
        "val":  val_metrics,
        "test": test_metrics,
        "grid_search_seconds": elapsed,
        "smote_used": use_smote,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Model 2: TF-IDF + Logistic Regression (L2)")
    print("=" * 60)

    train_df = load_split("train")
    val_df   = load_split("val")
    test_df  = load_split("test")

    print(f"\nLoaded splits — train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")

    all_results = {}
    summary_rows = []

    for aspect in ASPECTS:
        result = train_one_aspect(aspect, train_df, val_df, test_df)
        if result is None:
            continue
        all_results[aspect] = result

        # Build summary row
        summary_rows.append({
            "aspect": aspect,
            "task_type": result["task_type"],
            "n_train": result["n_train"],
            "n_val":   result["n_val"],
            "n_test":  result["n_test"],
            "best_C":         result["best_params"].get("lr__C"),
            "best_max_feats": result["best_params"].get("tfidf__max_features"),
            "best_ngram":     str(result["best_params"].get("tfidf__ngram_range")),
            "best_min_df":    result["best_params"].get("tfidf__min_df"),
            "cv_macro_f1":   round(result["best_cv_macro_f1"],   4),
            "val_macro_f1":  round(result["val"]["macro_f1"],    4),
            "test_macro_f1":   round(result["test"]["macro_f1"],    4),
            "test_micro_f1":   round(result["test"]["micro_f1"],    4),
            "test_weighted_f1":round(result["test"]["weighted_f1"], 4),
            "test_macro_precision": round(result["test"]["macro_precision"], 4),
            "test_macro_recall":    round(result["test"]["macro_recall"],    4),
        })

    # Save metrics
    metrics_path = RESULT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nMetrik lengkap: {metrics_path}")

    # Save summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_path = RESULT_DIR / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}")

    print("\n" + "=" * 60)
    print("  RINGKASAN — Model 2 (LR)")
    print("=" * 60)
    print(summary_df[[
        "aspect", "task_type", "test_macro_f1", "test_micro_f1", "test_weighted_f1"
    ]].to_string(index=False))
    avg_macro = summary_df["test_macro_f1"].mean()
    print(f"\n  Rata-rata test macro-F1: {avg_macro:.4f}  (target ≥ 0.75)")

    # Breakdown per task type
    for task in ["ternary", "binary"]:
        sub_summary = summary_df[summary_df["task_type"] == task]
        if len(sub_summary):
            avg = sub_summary["test_macro_f1"].mean()
            print(f"  Rata-rata {task:7s} ({len(sub_summary)} aspek): {avg:.4f}")


if __name__ == "__main__":
    main()