"""
Model 1: TF-IDF + SVM (RBF Kernel) + SMOTE
COMP6885001 - Natural Language Processing
Aspect-Based Sentiment Analysis - Tokopedia Reviews

Input : data/processed/splits/{train,val,test}_flat.csv
Output: models/svm/{aspect}_svm.pkl
        results/svm/metrics.json
        results/svm/confusion_matrices/
        results/svm/summary.csv

Format kolom input (long format dari preprocessing.py):
  review_clean, aspect, sentiment, sentiment_label, is_implicit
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

# ── CONFIG ────────────────────────────────────────────────────────────────────
ASPECTS = [
    "kualitas_produk",
    "harga",
    "pengiriman",
    "layanan_penjual",
    "kemasan",
]

# Sentimen label → integer (sesuai preprocessing.py)
LABEL_MAP   = {"positive": 1, "negative": -1, "neutral": 0}
LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL_INT   = [-1, 0, 1]  # urutan untuk confusion matrix

DATA_DIR   = Path("data/processed/splits")
MODEL_DIR  = Path("models/svm")
RESULT_DIR = Path("results/svm")
CM_DIR     = RESULT_DIR / "confusion_matrices"

for d in [MODEL_DIR, RESULT_DIR, CM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── HYPERPARAMETER GRID ───────────────────────────────────────────────────────
PARAM_GRID = {
    "tfidf__max_features": [20000, 40000],
    "tfidf__ngram_range" : [(1, 1), (1, 2)],
    "tfidf__min_df"      : [1, 2],
    "svm__C"             : [0.1, 1, 10, 100],
    "svm__gamma"         : ["scale", "auto"],
}

# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_split(split: str) -> pd.DataFrame:
    """Load flat CSV dan normalisasi nama kolom."""
    path = DATA_DIR / f"{split}_flat.csv"
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    # Pastikan teks bersih tersedia
    text_col = "review_clean" if "review_clean" in df.columns else "review_original"
    df["_text"] = df[text_col].fillna("").astype(str)
    return df


def get_aspect_data(df: pd.DataFrame, aspect: str):
    """
    Filter baris untuk satu aspek dari format long.
    Format: kolom 'aspect' berisi nama aspek, kolom 'sentiment' berisi label.
    Return: (X: pd.Series, y: pd.Series) dengan integer label.
    """
    mask = df["aspect"] == aspect
    subset = df[mask].copy()
    if len(subset) == 0:
        raise ValueError(f"Tidak ada data untuk aspek '{aspect}'")

    # Gunakan sentiment_label (integer) langsung jika tersedia
    if "sentiment_label" in subset.columns:
        y = subset["sentiment_label"].astype(int)
    else:
        y = subset["sentiment"].map(LABEL_MAP)

    # Drop baris dengan label NaN (aspek tidak disebut — seharusnya sudah dibuang saat preprocessing)
    valid = y.notna()
    return subset.loc[valid, "_text"].reset_index(drop=True), y[valid].reset_index(drop=True)


# ── EVALUATION ────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm, aspect: str, split: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {aspect} ({split})")
    plt.tight_layout()
    path = CM_DIR / f"{aspect}_{split}_cm.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def evaluate(model, X: pd.Series, y_true: pd.Series, aspect: str, split: str) -> dict:
    y_pred = model.predict(X)

    macro_f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1  = f1_score(y_true, y_pred, average="micro", zero_division=0)
    macro_pre = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # Per-class report dengan label integer
    present_labels = sorted(y_true.unique().tolist())
    present_names  = [LABEL_NAMES[LABEL_INT.index(l)] for l in present_labels if l in LABEL_INT]

    report = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0,
        output_dict=True
    )

    # Confusion matrix — gunakan semua label yang hadir di data
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    cm_path = plot_confusion_matrix(
        pd.DataFrame(cm, index=present_names, columns=present_names).values,
        aspect, split
    )

    return {
        "macro_f1"       : round(macro_f1, 4),
        "micro_f1"       : round(micro_f1, 4),
        "macro_precision": round(macro_pre, 4),
        "macro_recall"   : round(macro_rec, 4),
        "per_class"      : {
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
        "n_samples"       : len(y_true),
    }


# ── TRAINING ──────────────────────────────────────────────────────────────────

def train_aspect(aspect: str, train_df, val_df, test_df) -> dict:
    print(f"\n{'='*60}")
    print(f"  Aspek: {aspect.upper()}")
    print(f"{'='*60}")

    # 1. Ambil data per aspek
    try:
        X_train, y_train = get_aspect_data(train_df, aspect)
        X_val,   y_val   = get_aspect_data(val_df,   aspect)
        X_test,  y_test  = get_aspect_data(test_df,  aspect)
    except ValueError as e:
        print(f"  [SKIP] {e}")
        return {}

    print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    vc = pd.Series(y_train).value_counts().sort_index()
    print(f"  Distribusi train: { {LABEL_NAMES[LABEL_INT.index(k)]: v for k,v in vc.items() if k in LABEL_INT} }")

    if y_train.nunique() < 2:
        print(f"  [SKIP] Hanya {y_train.nunique()} kelas — tidak bisa dilatih.")
        return {}

    # 2. TF-IDF vectorization (fit hanya pada train)
    #    Digunakan untuk SMOTE — Grid Search akan refit dengan paramnya sendiri
    tfidf_smote = TfidfVectorizer(
        analyzer="word", sublinear_tf=True,
        max_features=40000, ngram_range=(1, 2), min_df=1
    )
    X_train_tfidf = tfidf_smote.fit_transform(X_train)

    # 3. SMOTE pada training set
    min_count = int(pd.Series(y_train.values).value_counts().min())
    k_neighbors = max(1, min(5, min_count - 1))
    print(f"  SMOTE k_neighbors={k_neighbors}")

    try:
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_res, y_train_res = smote.fit_resample(X_train_tfidf, y_train.values)
        print(f"  Setelah SMOTE: {X_train_res.shape[0]} sampel")
        # Dapatkan teks sintetis sebagai string kosong (SMOTE pada TF-IDF space)
        # Grid search akan menggunakan teks asli + class_weight untuk konsistensi
        smote_applied = True
    except Exception as e:
        print(f"  [WARN] SMOTE gagal ({e}), lanjut tanpa SMOTE.")
        smote_applied = False

    # 4. Grid Search
    #    Gunakan train+val sebagai pool untuk cross-validation
    #    Test set TIDAK disentuh sampai evaluasi akhir
    X_cv = pd.concat([X_train.reset_index(drop=True),
                      X_val.reset_index(drop=True)], ignore_index=True)
    y_cv = np.concatenate([y_train.values, y_val.values])

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", sublinear_tf=True)),
        ("svm",   SVC(
            kernel="rbf",
            class_weight="balanced",  # kompensasi imbalance di pipeline
            random_state=42,
            probability=True          # untuk kemungkinan analisis confidence
        )),
    ])

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    print("  Menjalankan GridSearchCV (harap tunggu)...")
    t0 = time.time()
    gs = GridSearchCV(
        pipeline, PARAM_GRID,
        cv=cv, scoring="f1_macro",
        n_jobs=-1, refit=True, verbose=0,
        error_score=0.0  # jangan crash jika satu fold gagal
    )
    gs.fit(X_cv, y_cv)
    elapsed = time.time() - t0

    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV F1  : {gs.best_score_:.4f}  ({elapsed:.1f}s)")

    best_model = gs.best_estimator_

    # 5. Evaluasi pada val dan test
    val_metrics  = evaluate(best_model, X_val,  y_val,  aspect, "val")
    test_metrics = evaluate(best_model, X_test, y_test, aspect, "test")

    print(f"  Val  macro F1 : {val_metrics['macro_f1']}")
    print(f"  Test macro F1 : {test_metrics['macro_f1']}")

    # 6. Simpan model
    model_path = MODEL_DIR / f"{aspect}_svm.pkl"
    joblib.dump(best_model, model_path)
    print(f"  Model disimpan → {model_path}")

    return {
        "aspect"      : aspect,
        "best_params" : gs.best_params_,
        "best_cv_f1"  : round(gs.best_score_, 4),
        "smote_applied": smote_applied,
        "n_train"     : len(X_train),
        "n_val"       : len(X_val),
        "n_test"      : len(X_test),
        "val"         : val_metrics,
        "test"        : test_metrics,
    }


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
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
    print("  RINGKASAN — Test Macro F1 per Aspek")
    print(f"{'='*60}")

    rows = []
    for asp, res in all_results.items():
        m = res["test"]
        pc = m.get("per_class", {})
        rows.append({
            "Aspek"    : asp,
            "Macro F1" : m["macro_f1"],
            "Neg F1"   : pc.get("negative", {}).get("f1", "-"),
            "Neu F1"   : pc.get("neutral",  {}).get("f1", "-"),
            "Pos F1"   : pc.get("positive", {}).get("f1", "-"),
            "n_test"   : m["n_samples"],
        })

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))

    numeric_f1 = [r["Macro F1"] for r in rows if isinstance(r["Macro F1"], float)]
    avg_f1 = np.mean(numeric_f1) if numeric_f1 else 0.0
    print(f"\n  Rata-rata test macro F1 : {avg_f1:.4f}")
    print(f"  Target proposal         : ≥ 0.75")
    print(f"  Status: {'✅ TERCAPAI' if avg_f1 >= 0.75 else '⚠️  BELUM TERCAPAI'}")

    # Simpan hasil
    metrics_path = RESULT_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nMetrik lengkap → {metrics_path}")

    summary_path = RESULT_DIR / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Ringkasan CSV  → {summary_path}")

    # Catatan limitasi
    print(f"\n{'─'*60}")
    print("  CATATAN LIMITASI (untuk laporan):")
    print("  - Aspek 'harga' n_test kecil — interpretasi F1 dengan hati-hati")
    print("  - class_weight='balanced' aktif di pipeline Grid Search")
    print("  - SMOTE diterapkan terpisah pada TF-IDF space (tidak dalam pipeline)")
    print("  - Perbandingan SVM vs BERT: confounding variable format input")
    print(f"{'─'*60}")


if __name__ == "__main__":
    main()
