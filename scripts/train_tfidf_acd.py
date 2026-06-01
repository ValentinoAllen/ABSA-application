"""
Engine TF-IDF ACD+ASC (4 kelas per-aspek) — dipakai oleh SVM & LR.
COMP6885001 — NLP / ABSA E-Commerce Indonesia

REDO: tiap klasifikator PER-ASPEK dilatih pada SEMUA ulasan (1 baris/ulasan/aspek).
Label per aspek:
  - ternary (kualitas_produk, harga) : {negative, neutral, positive, tidak_disebut}
  - binary  (pengiriman, layanan, kemasan): {negative, positive, tidak_disebut}
    (mentioned-neutral sudah di-drop saat regen dataset — Opsi B)

`tidak_disebut` = kelas tersendiri (deteksi aspek / ACD). Aspek absen -> tidak_disebut.

IMBALANCE none-dominan: pakai class_weight='balanced' (BUKAN SMOTE) — sesuai arahan.
SMOTE DINONAKTIFKAN.

SELEKSI hyperparam: per aspek, maksimalkan VAL combined = 0.5*(ACD_macroF1 + ASC_macroF1).
TEST tidak pernah disentuh (disimpan utuh untuk Fase 4).

Output (BARU, tidak menimpa): models/{tag}_acd/{aspect}_{suffix}.pkl,
                              results/{tag}_acd/{val_metrics.json, summary.csv}
"""
from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "processed" / "splits_acd"

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY_ASPECTS = {"kualitas_produk", "harga"}
NONE = "tidak_disebut"
SENTIMENTS_TERNARY = ["negative", "neutral", "positive"]
SENTIMENTS_BINARY = ["negative", "positive"]
SEED = 42


def valid_sentiments(aspect):
    return SENTIMENTS_TERNARY if aspect in TERNARY_ASPECTS else SENTIMENTS_BINARY


def load_flat(split):
    df = pd.read_csv(SPLITS / f"{split}_flat.csv")
    df["is_implicit"] = df["is_implicit"].astype(bool)
    return df


def aspect_subset(df, aspect):
    sub = df[df["aspect"] == aspect].copy()
    X = sub["review_clean"].astype(str).to_numpy()
    y = sub["label"].astype(str).to_numpy()
    impl = sub["is_implicit"].to_numpy()
    return X, y, impl


# ---------------- metrics (samakan dgn BERT) ----------------
def acd_asc_metrics(aspect, y_true, y_pred, implicit) -> Dict:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); implicit = np.asarray(implicit)
    gold_men = (y_true != NONE)
    pred_men = (y_pred != NONE)

    # ACD: mentioned sebagai kelas positif
    p, r, f, _ = precision_recall_fscore_support(
        gold_men.astype(int), pred_men.astype(int), labels=[1, 0], average=None, zero_division=0)
    acd_macro = f1_score(gold_men.astype(int), pred_men.astype(int), average="macro", zero_division=0)
    cm = confusion_matrix(gold_men.astype(int), pred_men.astype(int), labels=[1, 0]).tolist()

    expl = gold_men & (~implicit)
    impl = gold_men & (implicit)
    rec_expl = float(pred_men[expl].mean()) if expl.sum() else float("nan")
    rec_impl = float(pred_men[impl].mean()) if impl.sum() else float("nan")

    # ASC: macro-F1 sentimen pada gold-mentioned
    valid = valid_sentiments(aspect)
    m = gold_men
    asc_macro = f1_score(y_true[m], y_pred[m], labels=valid, average="macro", zero_division=0) if m.sum() else 0.0
    pred_none_on_men = int((y_pred[m] == NONE).sum())

    return {
        "acd_macro_f1": float(acd_macro),
        "mentioned_precision": float(p[0]), "mentioned_recall": float(r[0]), "mentioned_f1": float(f[0]),
        "none_precision": float(p[1]), "none_recall": float(r[1]), "none_f1": float(f[1]),
        "confusion_mentioned_none": cm,
        "recall_explicit": rec_expl, "n_explicit": int(expl.sum()),
        "recall_implicit": rec_impl, "n_implicit": int(impl.sum()),
        "asc_macro_f1": float(asc_macro), "n_mentioned": int(m.sum()),
        "pred_none_on_mentioned": pred_none_on_men,
        "combined": float(0.5 * (acd_macro + asc_macro)),
    }


# ---------------- estimator builders ----------------
def grid_for(model: str):
    if model == "svm":
        tfidf_grid = list(product([(1, 1), (1, 2)], [2]))           # (ngram, min_df)
        clf_grid = [{"C": 1}, {"C": 10}]
    else:  # lr
        tfidf_grid = list(product([(1, 1), (1, 2)], [1, 2]))
        clf_grid = [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]
    return tfidf_grid, clf_grid


def make_pipeline(model: str, ngram, min_df, clf_params):
    tfidf = TfidfVectorizer(analyzer="word", sublinear_tf=True, lowercase=False,
                            ngram_range=ngram, min_df=min_df, max_features=20000)
    if model == "svm":
        clf = SVC(kernel="rbf", gamma="scale", class_weight="balanced",
                  probability=True, random_state=SEED, **clf_params)
    else:
        clf = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000,
                                 class_weight="balanced", random_state=SEED, n_jobs=-1, **clf_params)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def main(model: str, tag: str, suffix: str):
    print(f"=== [FASE 3] Train TF-IDF ACD per-aspek | model={model} tag={tag} ===")
    print("    imbalance: class_weight='balanced' (SMOTE DINONAKTIFKAN)")
    out_model = PROJECT_ROOT / "models" / f"{tag}_acd"
    out_res = PROJECT_ROOT / "results" / f"{tag}_acd"
    out_model.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)

    tr = load_flat("train"); va = load_flat("val")
    tfidf_grid, clf_grid = grid_for(model)

    val_metrics = {}
    chosen = {}
    summary_rows = []
    for aspect in ASPECTS:
        Xtr, ytr, _ = aspect_subset(tr, aspect)
        Xva, yva, impl_va = aspect_subset(va, aspect)
        task = "binary" if aspect in BINARY_ASPECTS else "ternary"
        # cari combo terbaik via VAL combined
        best = {"combined": -1.0, "pipe": None, "params": None, "metrics": None}
        t0 = time.time()
        for (ngram, min_df), clf_params in product(tfidf_grid, clf_grid):
            pipe = make_pipeline(model, ngram, min_df, clf_params)
            pipe.fit(Xtr, ytr)
            yhat = pipe.predict(Xva)
            mt = acd_asc_metrics(aspect, yva, yhat, impl_va)
            if mt["combined"] > best["combined"]:
                best = {"combined": mt["combined"], "pipe": pipe,
                        "params": {"ngram_range": ngram, "min_df": min_df, **clf_params},
                        "metrics": mt}
        dt = time.time() - t0
        m = best["metrics"]
        chosen[aspect] = best["params"]
        val_metrics[aspect] = {"task": task, **m}
        print(f"  {aspect:18s} ({task}) best={best['params']}  "
              f"ACD_F1={m['acd_macro_f1']:.3f} (P={m['mentioned_precision']:.3f} R={m['mentioned_recall']:.3f}) "
              f"recR_expl={m['recall_explicit']:.3f} recR_IMPL={m['recall_implicit']:.3f} "
              f"ASC_F1={m['asc_macro_f1']:.3f} combined={m['combined']:.3f}  ({dt:.0f}s)")
        # simpan model terpilih
        joblib.dump(best["pipe"], out_model / f"{aspect}_{suffix}.pkl")
        summary_rows.append({"aspect": aspect, "task": task,
                             "acd_macro_f1": round(m["acd_macro_f1"], 4),
                             "mentioned_precision": round(m["mentioned_precision"], 4),
                             "mentioned_recall": round(m["mentioned_recall"], 4),
                             "recall_explicit": round(m["recall_explicit"], 4),
                             "recall_implicit": round(m["recall_implicit"], 4),
                             "asc_macro_f1": round(m["asc_macro_f1"], 4),
                             "combined": round(m["combined"], 4)})

    # ringkas rata-rata
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(out_res / "summary.csv", index=False)
    avg = {"acd_macro_f1": sdf["acd_macro_f1"].mean(), "asc_macro_f1": sdf["asc_macro_f1"].mean(),
           "recall_implicit": sdf["recall_implicit"].mean(), "recall_explicit": sdf["recall_explicit"].mean()}
    with open(out_res / "val_metrics.json", "w") as f:
        json.dump({"model": model, "tag": tag, "imbalance": "class_weight=balanced (no SMOTE)",
                   "selection": "VAL combined = 0.5*(ACD_macroF1 + ASC_macroF1)",
                   "chosen_params": chosen, "per_aspect": val_metrics, "avg": avg}, f, indent=2)

    print(f"\n=== RINGKAS VAL ({tag}) — rata-rata ACD_F1={avg['acd_macro_f1']:.4f} "
          f"ASC_F1={avg['asc_macro_f1']:.4f} recall_IMPL={avg['recall_implicit']:.4f} "
          f"recall_expl={avg['recall_explicit']:.4f} ===")
    print(sdf.to_string(index=False))
    print(f"\n✅ Model: {out_model}/  | results: {out_res}/")
