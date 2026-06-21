"""
ANALISIS LANJUTAN pada model _acd (4-kelas) — ANALISIS SAJA (read-only).
COMP6885001 — NLP / ABSA E-Commerce Indonesia

TIDAK ada retraining, TIDAK mengubah model/inference/predict(), TIDAK ada tuning.
Tiga analisis:
  A. Cross-domain per kategori produk (Rumusan Masalah #3) — in-domain slicing.
  B. Uji McNemar antar 4 model (signifikansi statistik perbedaan).
  C. Cohen's Kappa inter-annotator (Subbab 3.1.5) — BERGANTUNG gerbang data.

Langkah 0: prediksi per-instance 4 model pada test_pair (1120 baris), DISIMPAN dan
dipakai bersama oleh A & B (selaras per baris).

Output:
  results/extra_analysis/predictions_per_model.csv
  results/extra_analysis/cross_domain.json   (A)
  results/extra_analysis/mcnemar.json        (B)
  results/extra_analysis/kappa.json          (C — atau catatan gerbang gagal)
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "processed" / "splits_acd"
ANNOT = ROOT / "data" / "annotated" / "annotated_results.xlsx"
OUT = ROOT / "results" / "extra_analysis"
OUT.mkdir(parents=True, exist_ok=True)

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY = {"kualitas_produk", "harga"}
NONE = "tidak_disebut"
ID2_4 = {0: "negative", 1: "neutral", 2: "positive", 3: NONE}
AUX = {a: q for a, q in zip(ASPECTS, [
    "Bagaimana kualitas produk ini?", "Bagaimana harga produk ini?",
    "Bagaimana pengiriman produk ini?", "Bagaimana layanan penjual produk ini?",
    "Bagaimana kemasan produk ini?"])}
MODELS = ["indobert_acd", "indobertweet_acd", "svm_acd", "lr_acd"]
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

test = pd.read_csv(SPLITS / "test_pair.csv")
test["is_implicit"] = test["is_implicit"].astype(bool)
GOLD = test["label"].astype(str).to_numpy()
ASP = test["aspect"].to_numpy()
N = len(test)
GOLD_MEN = GOLD != NONE
print(f"TEST rows={N}  gold-mentioned={int(GOLD_MEN.sum())}  none={int((~GOLD_MEN).sum())}")


# predictors (re-run inferensi; identik suite, read-only)
@torch.no_grad()
def bert_predict(model_dir: Path) -> np.ndarray:
    tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").exists() else model_dir / "best_model"
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir / "best_model")).to(device).eval()
    sa = test["sentence_a"].astype(str).tolist()
    sb = test["sentence_b"].astype(str).tolist()
    preds = []
    for i in range(0, N, 64):
        enc = tok(sa[i:i+64], sb[i:i+64], max_length=128, padding="max_length",
                  truncation="only_first", return_tensors="pt").to(device)
        logit = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        preds.extend(logit.argmax(-1).cpu().tolist())
    del mdl
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.array([ID2_4[p] for p in preds])


def tfidf_predict(model_dir: Path, suffix: str) -> np.ndarray:
    models = {a: joblib.load(model_dir / f"{a}_{suffix}.pkl") for a in ASPECTS}
    sa = test["sentence_a"].astype(str).to_numpy()
    out = np.empty(N, dtype=object)
    for a in ASPECTS:
        m = ASP == a
        out[m] = models[a].predict(sa[m])
    return out.astype(str)


# LANGKAH 0 — prediksi per-instance
print("\n[Langkah 0] inferensi 4 model pada 1120 baris ...")
PRED: Dict[str, np.ndarray] = {}
PRED["indobert_acd"] = bert_predict(ROOT / "models/indobert_acd")
PRED["indobertweet_acd"] = bert_predict(ROOT / "models/indobertweet_acd")
PRED["svm_acd"] = tfidf_predict(ROOT / "models/svm_acd", "svm")
PRED["lr_acd"] = tfidf_predict(ROOT / "models/lr_acd", "lr")

# peta kategori produk per ulasan (gerbang A) via review_original -> review
ann = pd.read_excel(ANNOT)
ann["review"] = ann["review"].astype(str)
cat_map = ann.drop_duplicates("review").set_index("review")["product_category"]
CAT = test["review_original"].astype(str).map(cat_map).to_numpy()
cat_cover = pd.notna(CAT).sum()
print(f"[Langkah 0] kategori ter-join: {cat_cover}/{N} baris "
      f"({pd.Series(CAT).nunique(dropna=True)} kategori)")

# simpan prediksi per-baris (dipakai bersama A & B)
pred_df = pd.DataFrame({
    "row": np.arange(N), "aspect": ASP, "gold": GOLD,
    "gold_mentioned": GOLD_MEN, "is_implicit": test["is_implicit"].to_numpy(),
    "product_category": CAT,
})
for m in MODELS:
    pred_df[f"pred_{m}"] = PRED[m]
pred_df.to_csv(OUT / "predictions_per_model.csv", index=False)
print(f"[Langkah 0] prediksi per-baris -> {OUT/'predictions_per_model.csv'}")


# metrik (read-only)
def acd_mentioned_f1(gold, pred) -> float:
    gm = (gold != NONE).astype(int)
    pm = (pred != NONE).astype(int)
    return float(f1_score(gm, pm, pos_label=1, zero_division=0))


def asc_macro_f1(gold, pred, asp, mask) -> tuple[float, int, dict]:
    """ASC macro-F1 rata-rata antar aspek pada gold-mentioned dalam `mask`.
    Opsi B: aspek biner pakai label valid {neg,pos} (netral di-drop)."""
    flist, per = [], {}
    base = mask & (gold != NONE)
    for a in ASPECTS:
        m = base & (asp == a)
        if m.sum() == 0:
            continue
        valid = ["negative", "neutral", "positive"] if a in TERNARY else ["negative", "positive"]
        f = f1_score(gold[m], pred[m], labels=valid, average="macro", zero_division=0)
        per[a] = {"asc_macro_f1": float(f), "n": int(m.sum())}
        flist.append(f)
    avg = float(np.mean(flist)) if flist else float("nan")
    return avg, int(base.sum()), per


# BAGIAN A
print("\n" + "=" * 92)
print("BAGIAN A — CROSS-DOMAIN per kategori (in-domain slicing; BUKAN leave-one-domain-out)")
print("=" * 92)
CATS = ["elektronik", "fashion", "rumah_tangga"]
A = {"note": ("Cross-domain IN-DOMAIN: test diiris per kategori. Model dilatih pada "
              "campuran semua kategori, jadi ini BUKAN leave-one-domain-out (yang butuh "
              "retraining). Mengukur stabilitas performa antar kategori pada test."),
     "n_per_category_rows": {c: int((CAT == c).sum()) for c in CATS},
     "n_per_category_reviews": {c: int(test.loc[CAT == c, "review_original"].nunique()) for c in CATS},
     "per_model": {}}

for m in MODELS:
    A["per_model"][m] = {}
    for c in CATS:
        cmask = (CAT == c)
        acd_f1 = acd_mentioned_f1(GOLD[cmask], PRED[m][cmask])
        asc_f1, n_men, _ = asc_macro_f1(GOLD, PRED[m], ASP, cmask)
        A["per_model"][m][c] = {
            "acd_mentioned_f1": round(acd_f1, 4),
            "asc_macro_f1": (round(asc_f1, 4) if asc_f1 == asc_f1 else None),
            "n_rows": int(cmask.sum()), "n_gold_mentioned": n_men}

# A2 spread + target <=10 poin
print("\nA1/A2 — ACD mentioned-F1 per kategori (+ spread):")
hdr = f"{'model':17s} " + " ".join(f"{c[:11]:>12s}" for c in CATS) + f" {'spread':>8s} {'<=0.10?':>8s}"
print(hdr)
for m in MODELS:
    vals = [A["per_model"][m][c]["acd_mentioned_f1"] for c in CATS]
    spread = max(vals) - min(vals)
    A["per_model"][m]["acd_spread"] = round(spread, 4)
    A["per_model"][m]["acd_spread_within_10pts"] = bool(spread <= 0.10)
    print(f"{m:17s} " + " ".join(f"{v:12.3f}" for v in vals) +
          f" {spread:8.3f} {'YA' if spread <= 0.10 else 'TIDAK':>8s}")

print("\nA1/A2 — ASC macro-F1 (gold-mentioned) per kategori (+ spread):")
print(hdr)
for m in MODELS:
    vals = [A["per_model"][m][c]["asc_macro_f1"] for c in CATS]
    if any(v is None for v in vals):
        print(f"{m:17s}  (ada kategori tanpa gold-mentioned — lihat JSON)")
        continue
    spread = max(vals) - min(vals)
    A["per_model"][m]["asc_spread"] = round(spread, 4)
    A["per_model"][m]["asc_spread_within_10pts"] = bool(spread <= 0.10)
    print(f"{m:17s} " + " ".join(f"{v:12.3f}" for v in vals) +
          f" {spread:8.3f} {'YA' if spread <= 0.10 else 'TIDAK':>8s}")

print(f"\nn baris per kategori: {A['n_per_category_rows']}")
print(f"n ulasan per kategori: {A['n_per_category_reviews']}")
with open(OUT / "cross_domain.json", "w") as f:
    json.dump(A, f, indent=2)
print(f"-> {OUT/'cross_domain.json'}")


# BAGIAN B
def run_mcnemar(corr_a: np.ndarray, corr_b: np.ndarray) -> dict:
    """corr_* = array boolean 'benar?' per baris (aligned). McNemar correct/incorrect."""
    n11 = int(np.sum(corr_a & corr_b))            # keduanya benar
    b = int(np.sum(corr_a & ~corr_b))             # A benar, B salah
    c = int(np.sum(~corr_a & corr_b))             # A salah, B benar
    n00 = int(np.sum(~corr_a & ~corr_b))          # keduanya salah
    table = [[n11, b], [c, n00]]
    discordant = b + c
    exact = discordant < 25                        # exact bila discordant kecil
    res = mcnemar(table, exact=exact, correction=not exact)
    err_a = int(np.sum(~corr_a)); err_b = int(np.sum(~corr_b))
    fewer = "tie" if err_a == err_b else ("A" if err_a < err_b else "B")
    return {"n11_bothcorrect": n11, "b_Aonly_correct": b, "c_Bonly_correct": c,
            "n00_bothwrong": n00, "discordant": discordant,
            "method": "exact-binomial" if exact else "chi2-continuity",
            "statistic": float(res.statistic), "pvalue": float(res.pvalue),
            "significant_0.05": bool(res.pvalue < 0.05),
            "errors_A": err_a, "errors_B": err_b, "fewer_errors": fewer}


def pairwise(mask: np.ndarray) -> dict:
    corr = {m: (PRED[m][mask] == GOLD[mask]) for m in MODELS}
    out = {}
    for a, bm in itertools.combinations(MODELS, 2):
        r = run_mcnemar(corr[a], corr[bm])
        # terjemahkan 'fewer_errors' A/B -> nama model konkret
        r["model_fewer_errors"] = a if r["fewer_errors"] == "A" else (bm if r["fewer_errors"] == "B" else "tie")
        out[f"{a}__vs__{bm}"] = r
    return out, corr


print("\n" + "=" * 92)
print("BAGIAN B — Uji McNemar antar 4 model (correct/incorrect per baris)")
print("=" * 92)

# B1 — prediksi 4-kelas, test penuh 1120 (utama)
full_mask = np.ones(N, dtype=bool)
B1, corr_full = pairwise(full_mask)
print("\nB1 (UTAMA) — 4-kelas, 1120 baris. Akurasi 4-kelas per model:")
for m in MODELS:
    print(f"   {m:17s} acc={float((PRED[m]==GOLD).mean()):.4f}  errors={int((PRED[m]!=GOLD).sum())}")
print(f"\n{'pair':40s} {'b(Aonly)':9s} {'c(Bonly)':9s} {'disc':5s} {'method':16s} {'stat':9s} {'p':10s} {'sig':4s} fewer")
for k, r in B1.items():
    print(f"{k:40s} {r['b_Aonly_correct']:9d} {r['c_Bonly_correct']:9d} {r['discordant']:5d} "
          f"{r['method']:16s} {r['statistic']:9.3f} {r['pvalue']:10.2e} "
          f"{'*' if r['significant_0.05'] else '-':^4s} {r['model_fewer_errors']}")

# B2 — subset ASC (301 gold-mentioned) sekunder
B2, _ = pairwise(GOLD_MEN)
print(f"\nB2 (SEKUNDER) — subset gold-mentioned (n={int(GOLD_MEN.sum())}); benar = pred==gold:")
print(f"{'pair':40s} {'b':5s} {'c':5s} {'disc':5s} {'method':16s} {'p':10s} {'sig':4s} fewer")
for k, r in B2.items():
    print(f"{k:40s} {r['b_Aonly_correct']:5d} {r['c_Bonly_correct']:5d} {r['discordant']:5d} "
          f"{r['method']:16s} {r['pvalue']:10.2e} {'*' if r['significant_0.05'] else '-':^4s} "
          f"{r['model_fewer_errors']}")

# B3 — matriks 4x4 p-value (B1) + significansi
print("\nB3 — matriks p-value 4x4 (B1, α=0.05; '*'=signifikan, '—'=diagonal):")
short = {"indobert_acd": "IBERT", "indobertweet_acd": "ITweet", "svm_acd": "SVM", "lr_acd": "LR"}
pmat = {}
print(f"{'':9s}" + "".join(f"{short[m]:>12s}" for m in MODELS))
for a in MODELS:
    row = f"{short[a]:9s}"
    pmat[a] = {}
    for bm in MODELS:
        if a == bm:
            row += f"{'—':>12s}"; pmat[a][bm] = None; continue
        key = f"{a}__vs__{bm}" if f"{a}__vs__{bm}" in B1 else f"{bm}__vs__{a}"
        p = B1[key]["pvalue"]
        pmat[a][bm] = float(p)
        row += f"{p:>10.1e}{'*' if p < 0.05 else ' '} "
    print(row)

CAVEAT_B = ("Pasangan BERT (indobert/indobertweet) vs TF-IDF (svm/lr) mengandung CONFOUND "
            "FORMAT: BERT memakai sentence-pair (sentence_a + pertanyaan aspek), TF-IDF "
            "memakai single-sentence per-aspek. McNemar menunjukkan APAKAH beda signifikan, "
            "BUKAN KENAPA (arsitektur vs format tidak terpisahkan).")
print("\nCAVEAT:", CAVEAT_B)

with open(OUT / "mcnemar.json", "w") as f:
    json.dump({"alpha": 0.05,
               "B1_full_4class": B1, "B2_gold_mentioned": B2,
               "B3_pvalue_matrix": pmat,
               "acc_4class": {m: float((PRED[m] == GOLD).mean()) for m in MODELS},
               "n_full": int(N), "n_gold_mentioned": int(GOLD_MEN.sum()),
               "caveat_confound": CAVEAT_B}, f, indent=2)
print(f"-> {OUT/'mcnemar.json'}")


# BAGIAN C
print("\n" + "=" * 92)
print("BAGIAN C — GERBANG: anotasi independen dua annotator (Allen & Michael)?")
print("=" * 92)
# Cek sumber yang mungkin memuat DUA set label untuk ulasan yang sama.
ann_cols = list(ann.columns)
has_dual = False  # tidak ada kolom annotator / dua set label di file mana pun
c_report = {
    "gate": "FAILED",
    "looked_at": {
        "data/annotated/annotated_results.xlsx": {
            "sheets": ["Sheet1"], "rows": int(len(ann)),
            "columns": ann_cols,
            "finding": ("Hanya SATU set label konsolidasi per ulasan (satu kolom per aspek). "
                        "Tidak ada kolom identitas annotator maupun dua label berbeda untuk "
                        "ulasan yang sama."),
        },
        "data/annotated/to_annotate.xlsx": {
            "finding": "Template kosong (skema kolom sama), bukan hasil dua annotator."},
        "annotation_tool.py": {
            "finding": ("Tool anotasi single-user; ekspor 'annotated_<timestamp>.xlsx' tanpa "
                        "field annotator. Tidak menyimpan dua set label paralel.")},
        "repo_search": {
            "finding": ("Tidak ditemukan file overlap/dua-annotator (mis. *_michael, *_allen, "
                        "kappa, adjudication). Git history hanya 1 commit, tanpa file dihapus "
                        "yang relevan. Referensi cohen_kappa di scripts/debug_pengiriman.py "
                        "adalah agreement SVM-vs-LR (antar MODEL), bukan antar annotator.")},
    },
    "conclusion": ("Anotasi independen kedua annotator untuk 150 ulasan overlap TIDAK tersedia "
                   "di repo. Cohen's Kappa inter-annotator TIDAK dapat dihitung tanpa mengarang "
                   "data. BERHENTI di Bagian C — sediakan dua file label independen (atau kolom "
                   "annotator) untuk melanjutkan."),
}
print("GERBANG C: GAGAL —", c_report["conclusion"])
with open(OUT / "kappa.json", "w") as f:
    json.dump(c_report, f, indent=2)
print(f"-> {OUT/'kappa.json'}")

print("\n=== SELESAI: A (cross-domain) & B (McNemar) terhitung; C ditahan oleh gerbang data. ===")
