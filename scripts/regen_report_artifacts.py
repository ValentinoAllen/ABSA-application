"""
REGENERASI ARTEFAK LAPORAN — ANALISIS SAJA pada model _acd (4-kelas).
COMP6885001 — NLP / ABSA E-Commerce Indonesia

TIDAK ada retraining, TIDAK mengubah model/inference/predict(). Test READ-ONLY.
Sumber: results/acd_eval/report.json + results/extra_analysis/predictions_per_model.csv
        + models/lr_acd/*.pkl (hanya baca koefisien) + data/.../test_flat.csv (teks).

Output -> results/report_artifacts/*.json + *.png

  A. Tabel per-aspek 4 model: ACD mentioned-F1 + ASC macro-F1 per aspek.     (4.3)
  B. Recall EKSPLISIT vs IMPLISIT per model + rata-rata.                      (4.4 / RQ2)
  C. Koefisien lr_acd: top-15 fitur per kelas (pengiriman & kualitas_produk). (4.2.4)
  D. Contoh error: (i) TF-IDF salah pada aspek IMPLISIT tapi BERT benar,
     (ii) polar reversal. Teks + aspek + gold + prediksi tiap model.          (4.2.5)
  E. Confusion matrix 4-kelas IndoBERT.                                       (4.2.3/4.3)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "results" / "acd_eval" / "report.json"
PREDS = ROOT / "results" / "extra_analysis" / "predictions_per_model.csv"
TESTFLAT = ROOT / "data" / "processed" / "splits_acd" / "test_flat.csv"
OUT = ROOT / "results" / "report_artifacts"
OUT.mkdir(parents=True, exist_ok=True)

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
MODELS = ["indobert_acd", "indobertweet_acd", "svm_acd", "lr_acd"]
TFIDF_MODELS = ["svm_acd", "lr_acd"]
BERT_MODELS = ["indobert_acd", "indobertweet_acd"]
NONE = "tidak_disebut"
CLASSES4 = ["negative", "neutral", "positive", NONE]

with open(REPORT) as f:
    R = json.load(f)
pred = pd.read_csv(PREDS)
flat = pd.read_csv(TESTFLAT)  # aligned row-by-row dgn pred (sudah diverifikasi)
assert (pred["aspect"].values == flat["aspect"].values).all()
pred["review_clean"] = flat["review_clean"].values
pred["review_original"] = flat["review_original"].values


def r3(x):
    return None if x is None else round(float(x), 4)


print("=" * 96)
print("A. TABEL PER-ASPEK — ACD mentioned-F1 & ASC macro-F1 (4 model)  [Subbab 4.3]")
print("=" * 96)
tableA = {"metric_source": "results/acd_eval/report.json (acd.*.per_aspect.men_F1, asc_apple.*.per_aspect.asc_macro_f1)",
          "per_aspect": {}}
for asp in ASPECTS:
    tableA["per_aspect"][asp] = {}
    for m in MODELS:
        acd_f1 = R["acd"][m]["per_aspect"][asp]["men_F1"]
        asc_f1 = R["asc_apple"][m]["per_aspect"][asp]["asc_macro_f1"]
        n_men = R["acd"][m]["per_aspect"][asp]["n_mentioned"]
        tableA["per_aspect"][asp][m] = {"acd_mentioned_f1": r3(acd_f1),
                                        "asc_macro_f1": r3(asc_f1), "n_mentioned": int(n_men)}
# rata-rata per model lintas aspek
tableA["avg_over_aspects"] = {}
for m in MODELS:
    acd_vals = [R["acd"][m]["per_aspect"][a]["men_F1"] for a in ASPECTS]
    asc_vals = [R["asc_apple"][m]["per_aspect"][a]["asc_macro_f1"] for a in ASPECTS]
    tableA["avg_over_aspects"][m] = {"acd_mentioned_f1": r3(np.mean(acd_vals)),
                                     "asc_macro_f1": r3(np.mean(asc_vals))}

short = {"indobert_acd": "IndoBERT", "indobertweet_acd": "IndoBERTweet", "svm_acd": "SVM", "lr_acd": "LR"}
print("\n-- ACD mentioned-F1 per aspek --")
print(f"{'aspek':18s} {'n_men':>6s} " + " ".join(f"{short[m]:>13s}" for m in MODELS))
for asp in ASPECTS:
    nm = tableA['per_aspect'][asp][MODELS[0]]['n_mentioned']
    row = f"{asp:18s} {nm:6d} " + " ".join(f"{tableA['per_aspect'][asp][m]['acd_mentioned_f1']:13.3f}" for m in MODELS)
    print(row)
print(f"{'RATA-RATA':18s} {'':>6s} " + " ".join(f"{tableA['avg_over_aspects'][m]['acd_mentioned_f1']:13.3f}" for m in MODELS))

print("\n-- ASC macro-F1 (gold-mentioned) per aspek --")
print(f"{'aspek':18s} {'n_men':>6s} " + " ".join(f"{short[m]:>13s}" for m in MODELS))
for asp in ASPECTS:
    nm = tableA['per_aspect'][asp][MODELS[0]]['n_mentioned']
    row = f"{asp:18s} {nm:6d} " + " ".join(f"{tableA['per_aspect'][asp][m]['asc_macro_f1']:13.3f}" for m in MODELS)
    print(row)
print(f"{'RATA-RATA':18s} {'':>6s} " + " ".join(f"{tableA['avg_over_aspects'][m]['asc_macro_f1']:13.3f}" for m in MODELS))

with open(OUT / "table_A_per_aspect.json", "w") as f:
    json.dump(tableA, f, indent=2)
print(f"\n-> {OUT/'table_A_per_aspect.json'}")


print("\n" + "=" * 96)
print("B. RECALL EKSPLISIT vs IMPLISIT per model + rata-rata  [Subbab 4.4 / RQ2]")
print("=" * 96)
tableB = {"metric_source": "results/acd_eval/report.json (acd.*.recall_explicit / recall_implicit)",
          "per_model": {}}
for m in MODELS:
    re_ = R["acd"][m]["recall_explicit"]; ri = R["acd"][m]["recall_implicit"]
    tableB["per_model"][m] = {
        "recall_explicit": r3(re_), "n_explicit": int(R["acd"][m]["n_explicit"]),
        "recall_implicit": r3(ri), "n_implicit": int(R["acd"][m]["n_implicit"]),
        "gap_expl_minus_impl": r3(re_ - ri)}
tableB["average_over_models"] = {
    "recall_explicit": r3(np.mean([R["acd"][m]["recall_explicit"] for m in MODELS])),
    "recall_implicit": r3(np.mean([R["acd"][m]["recall_implicit"] for m in MODELS])),
    "gap_expl_minus_impl": r3(np.mean([R["acd"][m]["recall_explicit"] - R["acd"][m]["recall_implicit"] for m in MODELS])),
}
print(f"\n{'model':16s} {'R_explicit':>11s} {'(n)':>5s} {'R_implicit':>11s} {'(n)':>5s} {'gap':>7s}")
for m in MODELS:
    b = tableB["per_model"][m]
    print(f"{short[m]:16s} {b['recall_explicit']:11.3f} {b['n_explicit']:5d} "
          f"{b['recall_implicit']:11.3f} {b['n_implicit']:5d} {b['gap_expl_minus_impl']:7.3f}")
avg = tableB["average_over_models"]
print(f"{'RATA-RATA':16s} {avg['recall_explicit']:11.3f} {'':>5s} {avg['recall_implicit']:11.3f} {'':>5s} {avg['gap_expl_minus_impl']:7.3f}")
with open(OUT / "table_B_recall_expl_vs_impl.json", "w") as f:
    json.dump(tableB, f, indent=2)
print(f"\n-> {OUT/'table_B_recall_expl_vs_impl.json'}")


print("\n" + "=" * 96)
print("C. KOEFISIEN lr_acd — top-15 fitur per kelas (pengiriman & kualitas_produk)  [4.2.4]")
print("=" * 96)
TOPK = 15
LR_ACD_DIR = ROOT / "models" / "lr_acd"
COEF_JSON = OUT / "lr_coef_top_features.json"
_have_lr_acd = all((LR_ACD_DIR / f"{asp}_lr.pkl").exists()
                   for asp in ["pengiriman", "kualitas_produk"])

if _have_lr_acd:
    coefC = {"note": "Koefisien LogisticRegression (L2) per kelas dari models/lr_acd/*.pkl. "
                     "Nilai positif = mendorong ke kelas tsb. Termasuk kelas tidak_disebut.",
             "aspects": {}}
    for asp in ["pengiriman", "kualitas_produk"]:
        pipe = joblib.load(LR_ACD_DIR / f"{asp}_lr.pkl")
        tfidf = pipe.named_steps["tfidf"]; clf = pipe.named_steps["clf"]
        feats = np.array(tfidf.get_feature_names_out())
        classes = list(clf.classes_)
        coef = clf.coef_  # (n_classes, n_features)
        coefC["aspects"][asp] = {"classes": classes, "n_features": int(len(feats)),
                                 "best_params": None, "top_features": {}}
        print(f"\n### {asp}  (kelas: {classes})")
        for ci, cls in enumerate(classes):
            order = np.argsort(coef[ci])[::-1][:TOPK]
            items = [{"feature": str(feats[j]), "coef": round(float(coef[ci][j]), 4)} for j in order]
            coefC["aspects"][asp]["top_features"][cls] = items
            toks = ", ".join(f"{it['feature']}({it['coef']:.2f})" for it in items[:10])
            print(f"  [{cls:14s}] {toks} ...")

    with open(COEF_JSON, "w") as f:
        json.dump(coefC, f, indent=2, ensure_ascii=False)
    print(f"\n-> {COEF_JSON}")
else:
    # Fallback tanpa model: muat koefisien tersimpan agar Fig. 5 tetap dapat
    # dirender pada fresh clone tanpa melatih ulang models/lr_acd.
    with open(COEF_JSON, encoding="utf-8") as f:
        coefC = json.load(f)
    print(f"\n[fallback] {LR_ACD_DIR} tidak ada -> memuat koefisien dari {COEF_JSON}")

# --- bar charts (1 gambar per aspek; subplot per kelas) ---
for asp in ["pengiriman", "kualitas_produk"]:
    info = coefC["aspects"][asp]
    classes = info["classes"]
    n = len(classes)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 6.2), squeeze=False)
    axes = axes[0]
    palette = {"negative": "#d62728", "neutral": "#7f7f7f", "positive": "#2ca02c", NONE: "#1f77b4"}
    for ax, cls in zip(axes, classes):
        items = info["top_features"][cls][::-1]  # reverse -> highest on top
        names = [it["feature"] for it in items]
        vals = [it["coef"] for it in items]
        ax.barh(range(len(names)), vals, color=palette.get(cls, "#9467bd"))
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(f"{cls}", fontsize=11, fontweight="bold")
        ax.set_xlabel("koefisien LR", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Top-{TOPK} fitur TF-IDF per kelas — lr_acd / {asp}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    pngp = OUT / f"lr_coef_{asp}.png"
    fig.savefig(pngp, dpi=150)
    plt.close(fig)
    print(f"-> {pngp}")


print("\n" + "=" * 96)
print("D. CONTOH ERROR  [Subbab 4.2.5]")
print("=" * 96)


def row_payload(r):
    return {
        "row": int(r["row"]), "aspect": r["aspect"], "gold": r["gold"],
        "is_implicit": bool(r["is_implicit"]), "gold_mentioned": bool(r["gold_mentioned"]),
        "product_category": (None if pd.isna(r["product_category"]) else r["product_category"]),
        "review_original": r["review_original"], "review_clean": r["review_clean"],
        "pred": {m: r[f"pred_{m}"] for m in MODELS},
    }


POLAR = {"negative", "positive"}

# (i) TF-IDF salah pada aspek IMPLISIT tetapi BERT benar
# kriteria utama (ketat): implicit & gold-mentioned, KEDUA TF-IDF salah, KEDUA BERT benar
m_impl = pred["is_implicit"] & pred["gold_mentioned"]
both_tfidf_wrong = (pred["pred_svm_acd"] != pred["gold"]) & (pred["pred_lr_acd"] != pred["gold"])
both_bert_right = (pred["pred_indobert_acd"] == pred["gold"]) & (pred["pred_indobertweet_acd"] == pred["gold"])
caseI = pred[m_impl & both_tfidf_wrong & both_bert_right].copy()
# urut: utamakan kasus di mana TF-IDF benar2 MISS (prediksi tidak_disebut) -> kegagalan deteksi implisit
caseI["tfidf_missed"] = ((caseI["pred_svm_acd"] == NONE) & (caseI["pred_lr_acd"] == NONE)).astype(int)
caseI["txt_len"] = caseI["review_original"].astype(str).str.len()
n_avail_I = len(caseI)  # total kasus yg memenuhi kriteria (sebelum dedup utk penyajian)
# utamakan: TF-IDF benar2 miss (->tidak_disebut), variasi aspek, lalu teks ringkas (mudah dikutip)
caseI = caseI.sort_values(["tfidf_missed", "txt_len"], ascending=[False, True])
caseI = caseI.drop_duplicates("aspect").sort_values(["tfidf_missed", "txt_len"], ascending=[False, True])
pick_I = [row_payload(r) for _, r in caseI.head(3).iterrows()]

print(f"\n(i) IMPLISIT: kedua TF-IDF SALAH & kedua BERT BENAR  — tersedia {n_avail_I} kasus, ambil {len(pick_I)}:")
for k, p in enumerate(pick_I, 1):
    print(f"\n  [{k}] row={p['row']}  aspek={p['aspect']}  gold={p['gold']}  (implicit, {p['product_category']})")
    print(f"      teks: {p['review_original']}")
    print(f"      pred: IndoBERT={p['pred']['indobert_acd']} | IndoBERTweet={p['pred']['indobertweet_acd']} "
          f"| SVM={p['pred']['svm_acd']} | LR={p['pred']['lr_acd']}")

# (ii) polar reversal: gold polar (neg/pos) & ADA model yang prediksi polar BERLAWANAN
def is_reversal(r):
    if r["gold"] not in POLAR:
        return False
    opp = "positive" if r["gold"] == "negative" else "negative"
    return any(r[f"pred_{m}"] == opp for m in MODELS)

rev_mask = pred.apply(is_reversal, axis=1)
caseII = pred[rev_mask].copy()


def reversal_models(r):
    opp = "positive" if r["gold"] == "negative" else "negative"
    return [m for m in MODELS if r[f"pred_{m}"] == opp]


# utamakan kasus yang ada reversal di TF-IDF tetapi BERT benar (kontras paling tajam), lalu implicit
def rank_ii(r):
    revs = reversal_models(r)
    tfidf_rev = any(m in TFIDF_MODELS for m in revs)
    bert_ok = all(r[f"pred_{m}"] == r["gold"] for m in BERT_MODELS)
    return (int(tfidf_rev and bert_ok), int(bool(r["is_implicit"])), -len(revs))

caseII["rk"] = caseII.apply(rank_ii, axis=1)
caseII = caseII.sort_values("rk", ascending=False)
n_avail_II = len(caseII)
pick_II = []
for _, r in caseII.iterrows():
    p = row_payload(r)
    p["reversed_by"] = reversal_models(r)
    pick_II.append(p)
    if len(pick_II) >= 3:
        break

print(f"\n(ii) POLAR REVERSAL (gold polar, ada model prediksi lawannya) — tersedia {n_avail_II} kasus, ambil {len(pick_II)}:")
for k, p in enumerate(pick_II, 1):
    print(f"\n  [{k}] row={p['row']}  aspek={p['aspect']}  gold={p['gold']}  "
          f"(implicit={p['is_implicit']}, {p['product_category']})  reversed_by={p['reversed_by']}")
    print(f"      teks: {p['review_original']}")
    print(f"      pred: IndoBERT={p['pred']['indobert_acd']} | IndoBERTweet={p['pred']['indobertweet_acd']} "
          f"| SVM={p['pred']['svm_acd']} | LR={p['pred']['lr_acd']}")

errD = {"case_i_tfidf_miss_implicit_bert_correct": {
            "criteria": "is_implicit & gold_mentioned & both TF-IDF wrong & both BERT correct",
            "n_available": int(n_avail_I), "examples": pick_I},
        "case_ii_polar_reversal": {
            "criteria": "gold in {negative,positive} & >=1 model predicts opposite polarity; "
                        "diutamakan reversal pada TF-IDF dgn BERT benar",
            "n_available": int(n_avail_II), "examples": pick_II}}
with open(OUT / "error_examples.json", "w") as f:
    json.dump(errD, f, indent=2, ensure_ascii=False)
print(f"\n-> {OUT/'error_examples.json'}")


print("\n" + "=" * 96)
print("E. CONFUSION MATRIX 4-KELAS — IndoBERT  [4.2.3/4.3]")
print("=" * 96)
y_true = pred["gold"].astype(str).to_numpy()
y_pred = pred["pred_indobert_acd"].astype(str).to_numpy()
cm = confusion_matrix(y_true, y_pred, labels=CLASSES4)
cmE = {"model": "indobert_acd", "labels": CLASSES4, "matrix_counts": cm.tolist(),
       "row_normalized": (cm / cm.sum(axis=1, keepdims=True)).round(4).tolist(),
       "n": int(cm.sum()), "accuracy": r3((y_true == y_pred).mean())}
with open(OUT / "confusion_matrix_indobert_4class.json", "w") as f:
    json.dump(cmE, f, indent=2)

fig, ax = plt.subplots(figsize=(6.4, 5.6))
cmn = cm / cm.sum(axis=1, keepdims=True)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(CLASSES4, rotation=30, ha="right", fontsize=9)
ax.set_yticklabels(CLASSES4, fontsize=9)
ax.set_xlabel("Prediksi", fontsize=11); ax.set_ylabel("Gold", fontsize=11)
ax.set_title("Confusion matrix 4-kelas — IndoBERT (acd)\n(angka=count, warna=recall per baris)", fontsize=11)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i,j]}\n{cmn[i,j]*100:.0f}%", ha="center", va="center",
                fontsize=9, color="white" if cmn[i, j] > 0.5 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="recall (row-normalized)")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix_indobert_4class.png", dpi=150)
plt.close(fig)
print(f"\nlabels: {CLASSES4}")
for i, lab in enumerate(CLASSES4):
    print(f"  gold={lab:14s} -> " + " ".join(f"{cm[i,j]:4d}" for j in range(4)) + f"   (recall={cmn[i,i]:.3f})")
print(f"acc(4-class)={cmE['accuracy']}")
print(f"-> {OUT/'confusion_matrix_indobert_4class.json'}")
print(f"-> {OUT/'confusion_matrix_indobert_4class.png'}")

print("\n=== SELESAI. Semua artefak -> results/report_artifacts/ ===")
