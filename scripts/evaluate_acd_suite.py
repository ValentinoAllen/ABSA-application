"""
FASE 4 — Suite evaluasi adil ACD+ASC pada TEST (splits_acd), 4 model + baseline.
COMP6885001 — NLP / ABSA E-Commerce Indonesia

PERTAMA KALI test ACD disentuh. TIDAK ada tuning — hanya inferensi model final.

Laporan:
  1) ACD: PIMPIN dengan mentioned-class P/R/F1 + recall eksplisit/implisit
     (ACD-F1 agregat & none-class hanya sekunder — hindari inflasi deteksi none).
  2) Baseline regime 4-kelas (test penuh incl none): 'always-none' (lantai) &
     'majority-sentiment' (oracle, runtuh karena tak bisa none). Model harus kalahkan keduanya.
  3) ASC apple-to-apple: model baru 4-kelas vs model lama 3-kelas pada baris gold-mentioned
     test IDENTIK (301). Dokumentasikan trade-off ACD<->ASC.
  4) ASC pada baris is_implicit=True (deteksi + klasifikasi implisit).
  + consistent vs mixed; aspect-shuffle (BERT baru vs lama).

Output: results/acd_eval/{report.json, summary tables di stdout}
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix, accuracy_score
import joblib
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "processed" / "splits_acd"
OUT = ROOT / "results" / "acd_eval"; OUT.mkdir(parents=True, exist_ok=True)

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY = {"kualitas_produk", "harga"}
NONE = "tidak_disebut"
SENT = {"negative", "neutral", "positive"}
ID2_4 = {0: "negative", 1: "neutral", 2: "positive", 3: NONE}
ID2_3 = {0: "negative", 1: "neutral", 2: "positive"}
AUX = {a: q for a, q in zip(ASPECTS, [
    "Bagaimana kualitas produk ini?", "Bagaimana harga produk ini?",
    "Bagaimana pengiriman produk ini?", "Bagaimana layanan penjual produk ini?",
    "Bagaimana kemasan produk ini?"])}
SEED = 42
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

test = pd.read_csv(SPLITS / "test_pair.csv")
test["is_implicit"] = test["is_implicit"].astype(bool)
GOLD = test["label"].astype(str).to_numpy()
ASP = test["aspect"].to_numpy()
IMPL = test["is_implicit"].to_numpy()
GOLD_MEN = GOLD != NONE
N = len(test)
print(f"TEST rows={N}  gold-mentioned={int(GOLD_MEN.sum())}  none={int((~GOLD_MEN).sum())}  implicit(mentioned)={int((GOLD_MEN&IMPL).sum())}")


# ---------------- predictors ----------------
@torch.no_grad()
def bert_predict(model_dir: Path, id2: Dict, sb_override=None):
    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer") if (model_dir / "tokenizer").exists() else str(model_dir / "best_model"))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir / "best_model")).to(device).eval()
    sa = test["sentence_a"].astype(str).tolist()
    sb = (test["sentence_b"].astype(str).tolist() if sb_override is None
          else (sb_override if isinstance(sb_override, list) else [sb_override] * N))
    preds = []
    for i in range(0, N, 64):
        enc = tok(sa[i:i+64], sb[i:i+64], max_length=128, padding="max_length",
                  truncation="only_first", return_tensors="pt").to(device)
        logit = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        preds.extend(logit.argmax(-1).cpu().tolist())
    del mdl
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.array([id2[p] for p in preds])


def tfidf_predict(model_dir: Path, suffix: str):
    models = {a: joblib.load(model_dir / f"{a}_{suffix}.pkl") for a in ASPECTS}
    sa = test["sentence_a"].astype(str).to_numpy()
    out = np.empty(N, dtype=object)
    for a in ASPECTS:
        m = ASP == a
        out[m] = models[a].predict(sa[m])
    return out.astype(str)


# ---------------- metrics ----------------
def acd_block(pred) -> Dict:
    pred_men = pred != NONE
    p, r, f, _ = precision_recall_fscore_support(GOLD_MEN.astype(int), pred_men.astype(int),
                                                 labels=[1, 0], average=None, zero_division=0)
    macro = f1_score(GOLD_MEN.astype(int), pred_men.astype(int), average="macro", zero_division=0)
    cm = confusion_matrix(GOLD_MEN.astype(int), pred_men.astype(int), labels=[1, 0]).tolist()
    expl = GOLD_MEN & (~IMPL); impl = GOLD_MEN & IMPL
    res = {"mentioned_precision": float(p[0]), "mentioned_recall": float(r[0]), "mentioned_f1": float(f[0]),
           "none_precision": float(p[1]), "none_recall": float(r[1]), "none_f1": float(f[1]),
           "acd_macro_f1": float(macro), "confusion_men_none": cm,
           "recall_explicit": float(pred_men[expl].mean()), "n_explicit": int(expl.sum()),
           "recall_implicit": float(pred_men[impl].mean()), "n_implicit": int(impl.sum())}
    # per aspek mentioned P/R/F1
    per = {}
    for a in ASPECTS:
        m = ASP == a
        gm = GOLD_MEN[m].astype(int); pm = pred_men[m].astype(int)
        pp, rr, ff, _ = precision_recall_fscore_support(gm, pm, labels=[1, 0], average=None, zero_division=0)
        ie = m & GOLD_MEN & (~IMPL); ii = m & GOLD_MEN & IMPL
        per[a] = {"men_P": float(pp[0]), "men_R": float(rr[0]), "men_F1": float(ff[0]),
                  "n_mentioned": int(GOLD_MEN[m].sum()),
                  "recall_impl": float((pred_men[ii]).mean()) if ii.sum() else float("nan"), "n_impl": int(ii.sum()),
                  "recall_expl": float((pred_men[ie]).mean()) if ie.sum() else float("nan"), "n_expl": int(ie.sum())}
    res["per_aspect"] = per
    return res


def asc_block(pred, row_mask=None) -> Dict:
    """ASC macro-F1 per aspek pada gold-mentioned (opsional difilter row_mask, mis. implicit)."""
    per = {}; flist = []
    base = GOLD_MEN if row_mask is None else (GOLD_MEN & row_mask)
    for a in ASPECTS:
        m = (ASP == a) & base
        if m.sum() == 0:
            continue
        valid = ["negative", "neutral", "positive"] if a in TERNARY else ["negative", "positive"]
        macro = f1_score(GOLD[m], pred[m], labels=valid, average="macro", zero_division=0)
        acc = accuracy_score(GOLD[m], pred[m])
        per[a] = {"asc_macro_f1": float(macro), "acc": float(acc), "n": int(m.sum()),
                  "pred_none": int((pred[m] == NONE).sum())}
        flist.append(macro)
    return {"avg_asc_macro_f1": float(np.mean(flist)) if flist else 0.0, "per_aspect": per}


def overall4(pred) -> Dict:
    labs = ["negative", "neutral", "positive", NONE]
    return {"acc": float((pred == GOLD).mean()),
            "macro_f1_4class": float(f1_score(GOLD, pred, labels=labs, average="macro", zero_division=0))}


def aspect_shuffle(model_dir, id2):
    rng = random.Random(SEED)
    wrong = [AUX[rng.choice([x for x in ASPECTS if x != a])] for a in ASP]
    pc = bert_predict(model_dir, id2)
    pw = bert_predict(model_dir, id2, sb_override=wrong)
    return {"agreement": float((pc == pw).mean()),
            "acc4_correct": float((pc == GOLD).mean()), "acc4_wrong": float((pw == GOLD).mean())}


# ---------------- run models ----------------
print("\n[predict] models ...")
PRED = {}
PRED["indobert_acd"] = bert_predict(ROOT / "models/indobert_acd", ID2_4)
PRED["indobertweet_acd"] = bert_predict(ROOT / "models/indobertweet_acd", ID2_4)
PRED["svm_acd"] = tfidf_predict(ROOT / "models/svm_acd", "svm")
PRED["lr_acd"] = tfidf_predict(ROOT / "models/lr_acd", "lr")
# model lama 3-kelas (ASC-only) untuk apple-to-apple ASC
PRED["indobert_old"] = bert_predict(ROOT / "models/indobert", ID2_3)
PRED["indobertweet_old"] = bert_predict(ROOT / "models/indobertweet", ID2_3)

NEW_MODELS = ["indobert_acd", "indobertweet_acd", "svm_acd", "lr_acd"]

# ===== 1) ACD (lead mentioned-class) =====
print("\n" + "="*92)
print("1) ACD — PIMPIN dgn mentioned-class P/R/F1 + recall eksplisit/implisit (test penuh)")
print("="*92)
acd = {m: acd_block(PRED[m]) for m in NEW_MODELS}
print(f"{'model':16s} {'men_P':6s} {'men_R':6s} {'men_F1':6s} | {'recR_expl':9s} {'recR_IMPL':9s} | {'(sek)ACD-F1':11s} {'none_F1':7s}")
for m in NEW_MODELS:
    b = acd[m]
    print(f"{m:16s} {b['mentioned_precision']:.3f}  {b['mentioned_recall']:.3f}  {b['mentioned_f1']:.3f}  |  "
          f"{b['recall_explicit']:.3f}     {b['recall_implicit']:.3f}   |  {b['acd_macro_f1']:.3f}       {b['none_f1']:.3f}")
print("\nPer-aspek mentioned-F1 (recall implisit dlm kurung):")
print(f"{'model':16s} " + " ".join(f"{a[:8]:>14s}" for a in ASPECTS))
for m in NEW_MODELS:
    cells = []
    for a in ASPECTS:
        pa = acd[m]["per_aspect"][a]
        cells.append(f"{pa['men_F1']:.2f}(R{pa['recall_impl'] if pa['recall_impl']==pa['recall_impl'] else 0:.2f})")
    print(f"{m:16s} " + " ".join(f"{c:>14s}" for c in cells))

# ===== 2) Baselines regime 4-kelas =====
print("\n" + "="*92)
print("2) BASELINE regime 4-kelas (test penuh, incl none) — model HARUS kalahkan keduanya")
print("="*92)
pred_allnone = np.array([NONE] * N)
# majority-sentiment (oracle): mayoritas gold di antara aspek mentioned per review
rev_major = {}
for rev, g in test.groupby("sentence_a"):
    men = g[g["label"] != NONE]["label"]
    if len(men):
        vals, cts = np.unique(men, return_counts=True)
        rev_major[rev] = vals[np.argmax(cts)]
    else:
        rev_major[rev] = "positive"
pred_major = test["sentence_a"].map(rev_major).to_numpy().astype(str)
base = {"always_none": overall4(pred_allnone), "majority_sentiment(oracle)": overall4(pred_major)}
for m in NEW_MODELS:
    base[m] = overall4(PRED[m])
print(f"{'predictor':28s} {'acc':7s} {'macroF1_4class':14s}  mentioned_recall")
for k in ["always_none", "majority_sentiment(oracle)"] + NEW_MODELS:
    mr = (PRED[k] if k in PRED else (pred_allnone if k == "always_none" else pred_major))
    mrec = float(((mr != NONE) & GOLD_MEN).sum() / max(GOLD_MEN.sum(), 1))
    print(f"{k:28s} {base[k]['acc']:.3f}   {base[k]['macro_f1_4class']:.3f}          {mrec:.3f}")

# ===== 3) ASC apple-to-apple (gold-mentioned 301, identik) =====
print("\n" + "="*92)
print("3) ASC apple-to-apple pada gold-mentioned IDENTIK (301) — baru 4-kelas vs lama 3-kelas")
print("="*92)
asc = {m: asc_block(PRED[m]) for m in ["indobert_acd", "indobert_old", "indobertweet_acd", "indobertweet_old", "svm_acd", "lr_acd"]}
print(f"{'aspect':16s} {'IBERT_old':10s} {'IBERT_acd':10s} | {'ITweet_old':10s} {'ITweet_acd':10s} | {'svm_acd':8s} {'lr_acd':8s}")
for a in ASPECTS:
    def g(m):
        return asc[m]["per_aspect"].get(a, {}).get("asc_macro_f1", float("nan"))
    print(f"{a:16s} {g('indobert_old'):.4f}     {g('indobert_acd'):.4f}    | {g('indobertweet_old'):.4f}     {g('indobertweet_acd'):.4f}    | {g('svm_acd'):.4f}   {g('lr_acd'):.4f}")
print(f"{'AVG':16s} {asc['indobert_old']['avg_asc_macro_f1']:.4f}     {asc['indobert_acd']['avg_asc_macro_f1']:.4f}    | "
      f"{asc['indobertweet_old']['avg_asc_macro_f1']:.4f}     {asc['indobertweet_acd']['avg_asc_macro_f1']:.4f}    | "
      f"{asc['svm_acd']['avg_asc_macro_f1']:.4f}   {asc['lr_acd']['avg_asc_macro_f1']:.4f}")
# trade-off: berapa kali model baru memprediksi none pada gold-mentioned
print("\nTrade-off ACD<->ASC: prediksi 'none' pada baris gold-mentioned (jadi error ASC):")
for m in ["indobert_acd", "indobertweet_acd", "svm_acd", "lr_acd"]:
    tot = sum(asc[m]["per_aspect"][a]["pred_none"] for a in asc[m]["per_aspect"])
    print(f"   {m:16s} pred_none_on_mentioned={tot} / {int(GOLD_MEN.sum())}")

# ===== 4) ASC pada baris implisit =====
print("\n" + "="*92)
print("4) ASC pada gold-mentioned & is_implicit=True (deteksi+klasifikasi implisit)")
print("="*92)
asc_impl = {m: asc_block(PRED[m], row_mask=IMPL) for m in ["indobert_acd", "indobert_old", "indobertweet_acd", "indobertweet_old", "svm_acd", "lr_acd"]}
print(f"  n implicit gold-mentioned = {int((GOLD_MEN&IMPL).sum())}")
print(f"{'model':18s} avg_ASC_macroF1(implisit)")
for m in ["indobert_old", "indobert_acd", "indobertweet_old", "indobertweet_acd", "svm_acd", "lr_acd"]:
    print(f"  {m:18s} {asc_impl[m]['avg_asc_macro_f1']:.4f}")

# ===== 5) consistent vs mixed + aspect-shuffle =====
print("\n" + "="*92)
print("5) consistent vs mixed (akurasi pada gold-mentioned) + aspect-shuffle (BERT)")
print("="*92)
# klasifikasi review consistent/mixed dari gold mentioned
rev_class = {}
for rev, g in test.groupby("sentence_a"):
    pol = set(x for x in g["label"] if x in ("negative", "positive"))
    rev_class[rev] = "mixed" if len(pol) >= 2 else "consistent"
review_of = test["sentence_a"].map(rev_class).to_numpy()
for m in NEW_MODELS:
    line = f"  {m:16s}"
    for klass in ["consistent", "mixed"]:
        mask = GOLD_MEN & (review_of == klass)
        acc = float((PRED[m][mask] == GOLD[mask]).mean()) if mask.sum() else float("nan")
        line += f"  {klass}={acc:.3f}(n={int(mask.sum())})"
    print(line)
print("\nAspect-shuffle (test penuh 1120): agreement BENAR vs ACAK — TURUN = conditioning")
shuf = {}
for tag, mdir, id2 in [("indobert_old", ROOT/"models/indobert", ID2_3),
                       ("indobert_acd", ROOT/"models/indobert_acd", ID2_4),
                       ("indobertweet_old", ROOT/"models/indobertweet", ID2_3),
                       ("indobertweet_acd", ROOT/"models/indobertweet_acd", ID2_4)]:
    s = aspect_shuffle(mdir, id2)
    shuf[tag] = s
    print(f"  {tag:18s} agreement={s['agreement']:.4f}  acc4_benar={s['acc4_correct']:.4f} acc4_acak={s['acc4_wrong']:.4f}")

# save
report = {"n_test": int(N), "n_mentioned": int(GOLD_MEN.sum()),
          "acd": acd, "baselines": base, "asc_apple": {k: v for k, v in asc.items()},
          "asc_implicit": {k: v["avg_asc_macro_f1"] for k, v in asc_impl.items()},
          "aspect_shuffle": shuf}
with open(OUT / "report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"\n✅ Report → {OUT/'report.json'}")
