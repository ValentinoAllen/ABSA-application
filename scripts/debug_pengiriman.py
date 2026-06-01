"""
Debug: Investigasi drop F1 pada aspek `pengiriman` (SVM 0.82 → LR 0.62)

Pertanyaan yang ingin dijawab:
1. Apakah error-nya systematic (kelas mana yang drop)?
2. Apakah LR over-predict kelas mayoritas (positive)?
3. Apakah ada perbedaan threshold/calibration?
4. Apakah ini cuma efek random seed / instability di small data?

Output: results/lr/analysis/debug_pengiriman.txt + plot
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, classification_report,
    cohen_kappa_score, f1_score
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ASPECT = "pengiriman"
DATA_DIR = Path("data/processed/splits")
SVM_MODEL = Path("models/svm") / f"{ASPECT}_svm.pkl"
LR_MODEL  = Path("models/lr")  / f"{ASPECT}_lr.pkl"

OUT = Path("results/lr/analysis")
OUT.mkdir(parents=True, exist_ok=True)

CSV_LABEL_MAP = {-1: 0, 0: 1, 1: 2}
LABEL_NAMES = ["negative", "neutral", "positive"]
INV = {0: "negative", 1: "neutral", 2: "positive"}


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
def load_test():
    df = pd.read_csv(DATA_DIR / "test_flat.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    sub = df[df["aspect"] == ASPECT].dropna(subset=["sentiment_label", "review_clean"]).copy()
    sub = sub[sub["review_clean"].astype(str).str.strip() != ""]
    sub["sentiment_label"] = sub["sentiment_label"].astype(float).astype(int)
    sub = sub[sub["sentiment_label"].isin(CSV_LABEL_MAP.keys())]
    return sub.reset_index(drop=True)


def main():
    print("=" * 70)
    print(f"  DEBUG: {ASPECT}  —  SVM vs LR")
    print("=" * 70)

    test = load_test()
    X = np.asarray(test["review_clean"].astype(str).tolist(), dtype=object)
    y_true = test["sentiment_label"].map(CSV_LABEL_MAP).astype(int).to_numpy()

    print(f"\n  Test size: {len(test)}")
    dist = {INV[k]: int(v) for k, v in zip(*np.unique(y_true, return_counts=True))}
    print(f"  Test dist: {dist}")

    # Predictions
    svm = joblib.load(SVM_MODEL)
    lr  = joblib.load(LR_MODEL)
    y_svm = svm.predict(X)
    y_lr  = lr.predict(X)

    # ─── Macro F1 sanity check ─────────────────────────
    print("\n─── Macro F1 (per-class) ───")
    print(f"  SVM macro F1: {f1_score(y_true, y_svm, average='macro', zero_division=0):.4f}")
    print(f"  LR  macro F1: {f1_score(y_true, y_lr,  average='macro', zero_division=0):.4f}")

    # ─── Per-class breakdown ───────────────────────────
    print("\n─── Per-class F1 ───")
    f1_svm = f1_score(y_true, y_svm, average=None, labels=[0, 1, 2], zero_division=0)
    f1_lr  = f1_score(y_true, y_lr,  average=None, labels=[0, 1, 2], zero_division=0)
    df_f1 = pd.DataFrame({
        "class":   LABEL_NAMES,
        "support": [int((y_true == c).sum()) for c in [0, 1, 2]],
        "f1_svm":  np.round(f1_svm, 4),
        "f1_lr":   np.round(f1_lr,  4),
        "delta":   np.round(f1_lr - f1_svm, 4),
    })
    print(df_f1.to_string(index=False))

    # ─── Confusion matrices side-by-side ───────────────
    print("\n─── Confusion matrices ───")
    cm_svm = confusion_matrix(y_true, y_svm, labels=[0, 1, 2])
    cm_lr  = confusion_matrix(y_true, y_lr,  labels=[0, 1, 2])
    print(f"\nSVM:")
    print(pd.DataFrame(cm_svm, index=[f"true_{n}" for n in LABEL_NAMES],
                       columns=[f"pred_{n}" for n in LABEL_NAMES]).to_string())
    print(f"\nLR:")
    print(pd.DataFrame(cm_lr, index=[f"true_{n}" for n in LABEL_NAMES],
                       columns=[f"pred_{n}" for n in LABEL_NAMES]).to_string())

    # ─── Prediction distribution ───────────────────────
    print("\n─── Distribusi prediksi (apakah ada bias kelas?) ───")
    pred_dist = pd.DataFrame({
        "class": LABEL_NAMES,
        "true":  [int((y_true == c).sum()) for c in [0, 1, 2]],
        "pred_svm": [int((y_svm == c).sum()) for c in [0, 1, 2]],
        "pred_lr":  [int((y_lr  == c).sum()) for c in [0, 1, 2]],
    })
    print(pred_dist.to_string(index=False))

    # ─── Kasus di mana SVM benar tapi LR salah ─────────
    svm_right_lr_wrong = (y_svm == y_true) & (y_lr != y_true)
    lr_right_svm_wrong = (y_lr == y_true) & (y_svm != y_true)
    both_wrong         = (y_svm != y_true) & (y_lr != y_true)
    both_right         = (y_svm == y_true) & (y_lr == y_true)

    print(f"\n─── Decomposition of {len(test)} predictions ───")
    print(f"  Both right         : {both_right.sum():>3}  ({both_right.mean()*100:5.1f}%)")
    print(f"  Both wrong         : {both_wrong.sum():>3}  ({both_wrong.mean()*100:5.1f}%)")
    print(f"  SVM right, LR wrong: {svm_right_lr_wrong.sum():>3}  ← inilah yang menyebabkan drop")
    print(f"  LR right, SVM wrong: {lr_right_svm_wrong.sum():>3}")

    # ─── Cohen kappa antar dua model (agreement) ───────
    kappa = cohen_kappa_score(y_svm, y_lr)
    print(f"\n  Cohen κ (SVM vs LR agreement): {kappa:.4f}")
    print("    (1 = identik, 0 = chance, <0 = lebih buruk dari acak)")

    # ─── Tampilkan 10 kasus di mana SVM benar tapi LR salah ───
    print(f"\n─── 10 contoh kasus SVM-benar / LR-salah ───")
    err_idx = np.where(svm_right_lr_wrong)[0]
    if len(err_idx) > 0:
        # Get LR confidence on these
        proba_lr = lr.predict_proba(X)
        for i in err_idx[:10]:
            text = str(test.iloc[i]["review_clean"])
            text_short = text[:100] + ("…" if len(text) > 100 else "")
            print(f"\n  [{i}] true={INV[int(y_true[i])]} | SVM={INV[int(y_svm[i])]} | LR={INV[int(y_lr[i])]}")
            print(f"       LR proba: neg={proba_lr[i,0]:.2f} neu={proba_lr[i,1]:.2f} pos={proba_lr[i,2]:.2f}")
            print(f"       text: {text_short}")

    # ─── Visualization ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm_svm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                cbar=False, ax=axes[0])
    axes[0].set_title(f"SVM — {ASPECT} (macro F1 = {f1_score(y_true, y_svm, average='macro', zero_division=0):.3f})")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_lr, annot=True, fmt="d", cmap="Purples",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                cbar=False, ax=axes[1])
    axes[1].set_title(f"LR — {ASPECT} (macro F1 = {f1_score(y_true, y_lr, average='macro', zero_division=0):.3f})")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(OUT / f"debug_{ASPECT}_svm_vs_lr.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot: {OUT / f'debug_{ASPECT}_svm_vs_lr.png'}")

    # ─── Save decomposition table ──────────────────────
    debug_df = test.copy()
    debug_df["true"]    = [INV[int(v)] for v in y_true]
    debug_df["pred_svm"] = [INV[int(v)] for v in y_svm]
    debug_df["pred_lr"]  = [INV[int(v)] for v in y_lr]
    debug_df["case"] = np.select(
        [both_right, both_wrong, svm_right_lr_wrong, lr_right_svm_wrong],
        ["both_right", "both_wrong", "svm_right_lr_wrong", "lr_right_svm_wrong"],
        default="other"
    )
    keep = ["review_clean", "true", "pred_svm", "pred_lr", "case"]
    debug_df[keep].to_csv(OUT / f"debug_{ASPECT}_decomposition.csv", index=False)
    print(f"  Tabel: {OUT / f'debug_{ASPECT}_decomposition.csv'}")


if __name__ == "__main__":
    main()
