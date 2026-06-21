"""
recompute_controlled.py  (v2 — merge BERT-from-ppm + TF-IDF baru)
================================================================================
Menghitung ULANG Tabel I-V versi TERKONTROL dengan menggabungkan:
  - Prediksi BERT 4-kelas PENUH (1.120 baris) dari predictions_per_model.csv
    (kolom pred_indobert_acd / pred_indobertweet_acd) - sudah berisi tidak_disebut,
    is_implicit, dan product_category.
  - Prediksi TF-IDF BARU (sentence-pair unified) dari results/svm_sp & lr_sp
    (predictions_test.csv) - menggantikan kolom TF-IDF lama (per-aspek) di ppm.

Kenapa begini: file results/indobert/predictions_test.csv ternyata HANYA berisi
301 baris mentioned (ASC saja) -> ACD jadi trivial 1.000 dan McNemar tak selaras.
predictions_per_model.csv adalah satu-satunya sumber BERT 4-kelas penuh yang benar
(diverifikasi: IndoBERT ACD-F1 0,789 / ASC 0,794 / implicit 0,899).

Penyelarasan baris (kunci, bukan posisi):
  ppm tidak punya review_id. Maka ppm dijangkar ke splits_acd/test.csv secara
  posisional DENGAN verifikasi ketat (aspect+gold+is_implicit harus identik baris
  per baris). Setelah review_original menempel ke ppm, prediksi TF-IDF baru
  digabung lewat kunci (review_original, aspect) sehingga tahan beda urutan.

Jalankan dari root proyek:
    python scripts/recompute_controlled.py
Sesuaikan PATH di blok KONFIGURASI bila perlu.
"""
from __future__ import annotations
import json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, chi2

# KONFIGURASI
ROOT = Path(__file__).resolve().parents[1]
PPM_PATH    = ROOT / "results/extra_analysis/predictions_per_model.csv"
# splits_acd memakai nama *_flat.csv (bukan test.csv) -> cari otomatis.
SPLITS_DIR  = ROOT / "data/processed/splits_acd"
SPLITS_TEST_PATTERNS = ["test.csv", "test_acd.csv", "test_flat.csv",
                        "test_sentence_pair.csv", "test_pair.csv"]
TFIDF_NEW   = {                       # prediksi TF-IDF BARU (sentence-pair)
    "TF-IDF + SVM": ROOT / "results/svm_sp/predictions_test.csv",
    "TF-IDF + LR":  ROOT / "results/lr_sp/predictions_test.csv",
}
BERT_COLS   = {                       # kolom BERT 4-kelas penuh di ppm
    "IndoBERT":     "pred_indobert_acd",
    "IndoBERTweet": "pred_indobertweet_acd",
}
MODEL_ORDER = ["TF-IDF + SVM", "TF-IDF + LR", "IndoBERT", "IndoBERTweet"]

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}
NOT_MENTIONED = "tidak_disebut"

SENT_MAP = {-1: "negative", 0: "neutral", 1: "positive",
            "-1": "negative", "0": "neutral", "1": "positive",
            "negative": "negative", "neutral": "neutral", "positive": "positive",
            "negatif": "negative", "netral": "neutral", "positif": "positive",
            NOT_MENTIONED: NOT_MENTIONED, "none": NOT_MENTIONED, "": NOT_MENTIONED}

KEY_C = ["review_id", "review_original", "review_clean", "id"]
GOLD_C = ["gold", "gold_label", "label", "y_true"]
ASP_C = ["aspect", "aspek"]
PRED_C = ["pred", "prediction", "y_pred"]
DOM_C = ["domain", "product_category", "category", "kategori"]
IMP_C = ["is_implicit", "implicit"]


def _pick(df, c, req=True, what=""):
    for x in c:
        if x in df.columns:
            return x
    if req:
        raise KeyError(f"Kolom {what or c} tak ada; tersedia: {list(df.columns)}")
    return None


def _lab(v):
    if pd.isna(v):
        return NOT_MENTIONED
    if isinstance(v, str):
        s = v.strip().lower().replace(" ", "_")
        if s in SENT_MAP: return SENT_MAP[s]
        if s in ("nan", "none", "tidak_disebut", "tidakdisebut", "not_mentioned"):
            return NOT_MENTIONED
    if v in SENT_MAP: return SENT_MAP[v]
    try: return SENT_MAP[int(float(v))]
    except Exception: return str(v)


def _norm_aspect(s):
    return s.astype(str).str.strip().str.lower().str.replace(" ", "_")


def _imp_int(s):
    if s.dtype == bool:
        return s.astype(int)
    return (s.astype(str).str.strip().str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
            .fillna(pd.to_numeric(s, errors="coerce")).fillna(0).astype(int))


# build merged spine
def build_spine() -> pd.DataFrame:
    print("\n[1] Membangun spine gabungan (BERT dari ppm + TF-IDF baru):")
    if not PPM_PATH.exists():
        raise SystemExit(f"  ppm tak ditemukan: {PPM_PATH}")
    # cari file test di splits_acd lewat pola nama, pilih yang punya review key + label
    test_path = None
    for pat in SPLITS_TEST_PATTERNS:
        cand = SPLITS_DIR / pat
        if cand.exists():
            cols = pd.read_csv(cand, nrows=1).columns
            if any(c in cols for c in ["review_original", "review_clean", "review_id"]) \
               and any(c in cols for c in ["label", "gold"]):
                test_path = cand
                break
    if test_path is None:
        raise SystemExit(
            f"  Tak ada file test yang cocok di {SPLITS_DIR} "
            f"(dicari: {SPLITS_TEST_PATTERNS}). Pastikan splits_acd/ berisi "
            f"test_flat.csv dengan kolom review_original + label + is_implicit.")
    print(f"  File test (anchor): {test_path.name}")

    ppm = pd.read_csv(PPM_PATH)
    ppm["aspect"] = _norm_aspect(ppm[_pick(ppm, ASP_C, what="aspect@ppm")])
    ppm["gold"] = ppm[_pick(ppm, GOLD_C, what="gold@ppm")].map(_lab)
    ppm["is_implicit"] = _imp_int(ppm[_pick(ppm, IMP_C, what="is_implicit@ppm")])
    ppm["domain"] = _norm_aspect(ppm[_pick(ppm, DOM_C, what="domain@ppm")])
    for name, col in BERT_COLS.items():
        if col not in ppm.columns:
            raise SystemExit(f"  Kolom BERT '{col}' tak ada di ppm.")
        ppm[f"pred::{name}"] = ppm[col].map(_lab)
    print(f"  ppm: {len(ppm)} baris, kolom BERT {list(BERT_COLS.values())} OK.")

    # jangkar ppm -> splits_acd/test.csv (posisional + verifikasi ketat)
    test = pd.read_csv(test_path)
    rk = next((c for c in KEY_C if c in test.columns), None) or \
         _pick(test, ["review_original", "review_clean"], what="review key@test")
    test_key = test[rk].astype(str)
    test_aspect = _norm_aspect(test[_pick(test, ASP_C, what="aspect@test")])
    test_gold = test[_pick(test, GOLD_C + ["label"], what="gold@test")].map(_lab)
    test_imp = _imp_int(test[_pick(test, IMP_C, what="is_implicit@test")])

    if len(test) != len(ppm):
        raise SystemExit(f"  GAGAL jangkar: len(test)={len(test)} != len(ppm)={len(ppm)}.")
    da = int((ppm["aspect"].values != test_aspect.values).sum())
    dg = int((ppm["gold"].values != test_gold.values).sum())
    di = int((ppm["is_implicit"].values != test_imp.values).sum())
    if da + dg + di != 0:
        raise SystemExit(
            f"  GAGAL jangkar posisional: mismatch aspect={da}, gold={dg}, "
            f"is_implicit={di}. ppm dan splits_acd/test.csv tidak berurutan sama; "
            f"lapor ke saya agar dibuat penjangkaran berbasis kunci.")
    ppm["review_id"] = test_key.values
    print(f"  Jangkar OK - review_original menempel ke ppm (kunci='{rk}').")

    # merge TF-IDF baru via (review_id, aspect) - berbasis kunci
    spine = ppm[["review_id", "aspect", "domain", "is_implicit", "gold"]
                + [f"pred::{n}" for n in BERT_COLS]].copy()
    for name, path in TFIDF_NEW.items():
        if not Path(path).exists():
            raise SystemExit(f"  TF-IDF '{name}' tak ditemukan: {path}")
        t = pd.read_csv(path)
        t["review_id"] = t[_pick(t, KEY_C, what=f"key@{name}")].astype(str)
        t["aspect"] = _norm_aspect(t[_pick(t, ASP_C, what=f"aspect@{name}")])
        t["g2"] = t[_pick(t, GOLD_C, what=f"gold@{name}")].map(_lab)
        t["p2"] = t[_pick(t, PRED_C, what=f"pred@{name}")].map(_lab)
        m = spine.merge(t[["review_id", "aspect", "g2", "p2"]],
                        on=["review_id", "aspect"], how="left")
        n_missing = int(m["p2"].isna().sum())
        if n_missing:
            raise SystemExit(
                f"  GAGAL merge '{name}': {n_missing} baris tak ketemu via "
                f"(review_id, aspect). Kunci TF-IDF mungkin beda dari splits_acd.")
        gold_disagree = int((m["gold"] != m["g2"]).sum())
        if gold_disagree:
            print(f"  PERINGATAN '{name}': {gold_disagree} baris gold beda "
                  f"antara ppm dan file TF-IDF (cek konsistensi split).")
        spine[f"pred::{name}"] = m["p2"].values
        print(f"  Merge '{name}': {len(t)} baris -> {n_missing} hilang. OK.")

    spine = spine.rename(columns={f"pred::{n}": n for n in
                                  list(BERT_COLS) + list(TFIDF_NEW)})
    print(f"  Spine final: {len(spine)} baris, model: {MODEL_ORDER}")
    return spine


# metrik dasar
def eff_sent(a):
    return ["negative", "positive"] if a in BINARY_ASPECTS else \
           ["negative", "neutral", "positive"]


def f1_macro(g, p, labels):
    g, p = np.asarray(g), np.asarray(p); fs = []
    for c in labels:
        tp = int(((p == c) & (g == c)).sum()); fp = int(((p == c) & (g != c)).sum())
        fn = int(((p != c) & (g == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(fs)) if fs else float("nan")


def acd_prf(g, p):
    g = np.asarray(g) != NOT_MENTIONED; p = np.asarray(p) != NOT_MENTIONED
    tp = int((g & p).sum()); fp = int((~g & p).sum()); fn = int((g & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def per_aspect(df, pred_col):
    out = {}
    for a in ASPECTS:
        s = df[df["aspect"] == a]
        if not len(s):
            continue
        p, r, f = acd_prf(s["gold"], s[pred_col])
        m = s["gold"] != NOT_MENTIONED
        asc = f1_macro(s["gold"][m], s[pred_col][m], eff_sent(a)) if m.any() else float("nan")
        out[a] = {"n_test": len(s), "n_mentioned": int(m.sum()),
                  "acd_p": p, "acd_r": r, "acd_f1": f, "asc_macro_f1": asc}
    return out


def overall(df, pred_col):
    pa = per_aspect(df, pred_col)
    acc = float((df["gold"] == df[pred_col]).mean())
    avg = lambda k: float(np.nanmean([pa[a][k] for a in pa]))
    return {"acc4": acc, "acd_p": avg("acd_p"), "acd_r": avg("acd_r"),
            "acd_f1": avg("acd_f1"), "asc_macro_f1": avg("asc_macro_f1"),
            "per_aspect": pa}


def implicit_recall(df, pred_col):
    sub = df[df["gold"] != NOT_MENTIONED]
    det = sub[pred_col] != NOT_MENTIONED
    res = {}
    for nm, mask in [("explicit", sub["is_implicit"] == 0),
                     ("implicit", sub["is_implicit"] == 1)]:
        n = int(mask.sum())
        res[nm] = {"n": n, "recall": float(det[mask].mean()) if n else float("nan")}
    return res


def cross_domain(df, pred_col):
    """Per-domain: ACD mentioned-F1 POOLED atas semua baris domain (robust);
    ASC macro-F1 = RATA-RATA per-aspek (label efektif Opsi B) pada baris
    gold-mentioned domain. Definisi ini konsisten dengan cross_domain.json yang
    sudah mapan (ACD pooled, ASC avg-per-aspek) dan dengan Tabel I (ASC avg-per-aspek)."""
    out = {}
    for dom in sorted(df["domain"].unique()):
        s = df[df["domain"] == dom]
        _, _, acd_f1 = acd_prf(s["gold"], s[pred_col])
        asc_per = []
        for a in ASPECTS:
            sa = s[s["aspect"] == a]
            m = sa["gold"] != NOT_MENTIONED
            if m.any():
                asc_per.append(f1_macro(sa["gold"][m], sa[pred_col][m], eff_sent(a)))
        asc = float(np.mean(asc_per)) if asc_per else float("nan")
        out[dom] = {"n": len(s), "acd_f1": acd_f1, "asc_macro_f1": asc}
    va = [v["acd_f1"] for v in out.values()]; vs = [v["asc_macro_f1"] for v in out.values()]
    out["_spread"] = {"acd_f1": float(np.nanmax(va) - np.nanmin(va)),
                      "asc_macro_f1": float(np.nanmax(vs) - np.nanmin(vs))}
    return out


def mcnemar(ca, cb):
    a = np.asarray(ca, bool); b = np.asarray(cb, bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); nd = n01 + n10
    if nd == 0:
        return {"b": n01, "c": n10, "p": 1.0, "test": "none"}
    if nd < 25:
        p = min(1.0, float(2 * binom.cdf(min(n01, n10), nd, 0.5)))
        return {"b": n01, "c": n10, "p": p, "test": "exact_binomial"}
    stat = (abs(n01 - n10) - 1) ** 2 / nd
    return {"b": n01, "c": n10, "p": float(chi2.sf(stat, 1)), "test": "chi2_cc"}


# main
def main():
    print("=" * 64)
    print("RECOMPUTE TERKONTROL v2 - Tabel I-V (BERT penuh + TF-IDF baru)")
    print("=" * 64)
    spine = build_spine()
    outdir = ROOT / "results/controlled_report"; outdir.mkdir(parents=True, exist_ok=True)
    allm = {}

    print("\n[2] Tabel I (overall) & II (per-aspek):")
    t1, t2 = [], []
    for name in MODEL_ORDER:
        o = overall(spine, name); allm[name] = o
        t1.append({"model": name, "acc4": round(o["acc4"], 3),
                   "acd_p": round(o["acd_p"], 3), "acd_r": round(o["acd_r"], 3),
                   "acd_f1": round(o["acd_f1"], 3), "asc_macro_f1": round(o["asc_macro_f1"], 3)})
        for a in ASPECTS:
            if a in o["per_aspect"]:
                pa = o["per_aspect"][a]
                t2.append({"model": name, "aspect": a, "n_test": pa["n_test"],
                           "n_mentioned": pa["n_mentioned"],
                           "acd_f1": round(pa["acd_f1"], 3),
                           "asc_macro_f1": round(pa["asc_macro_f1"], 3)})
    pd.DataFrame(t1).to_csv(outdir / "table1_overall.csv", index=False)
    pd.DataFrame(t2).to_csv(outdir / "table2_per_aspect.csv", index=False)
    print(pd.DataFrame(t1).to_string(index=False))

    print("\n[3] Tabel III (recall eksplisit vs implisit):")
    t3 = []
    for name in MODEL_ORDER:
        ir = implicit_recall(spine, name); allm[name]["implicit"] = ir
        t3.append({"model": name,
                   "recall_explicit": round(ir["explicit"]["recall"], 3),
                   "n_explicit": ir["explicit"]["n"],
                   "recall_implicit": round(ir["implicit"]["recall"], 3),
                   "n_implicit": ir["implicit"]["n"]})
    pd.DataFrame(t3).to_csv(outdir / "table3_implicit.csv", index=False)
    print(pd.DataFrame(t3).to_string(index=False))

    print("\n[4] Tabel IV (cross-domain ACD-F1 / ASC macro-F1 + spread):")
    t4 = []
    for name in MODEL_ORDER:
        cd = cross_domain(spine, name); allm[name]["cross_domain"] = cd
        row = {"model": name}
        for dom in cd:
            if dom == "_spread": continue
            row[f"{dom}_acd"] = round(cd[dom]["acd_f1"], 3)
            row[f"{dom}_asc"] = round(cd[dom]["asc_macro_f1"], 3)
        row["spread_acd"] = round(cd["_spread"]["acd_f1"], 3)
        row["spread_asc"] = round(cd["_spread"]["asc_macro_f1"], 3)
        t4.append(row)
    pd.DataFrame(t4).to_csv(outdir / "table4_cross_domain.csv", index=False)
    print(pd.DataFrame(t4).to_string(index=False))

    print("\n[5] Tabel V (McNemar berpasangan):")
    t5 = []
    corr = {n: (spine[n] == spine["gold"]).values for n in MODEL_ORDER}
    asc_mask = (spine["gold"] != NOT_MENTIONED).values
    for A, B in itertools.combinations(MODEL_ORDER, 2):
        m4 = mcnemar(corr[A], corr[B])
        mS = mcnemar(corr[A][asc_mask], corr[B][asc_mask])
        t5.append({"pair": f"{A} vs {B}", "n_4class": len(spine),
                   "p_4class": f"{m4['p']:.3g}", "test": m4["test"],
                   "n_asc": int(asc_mask.sum()), "p_asc": f"{mS['p']:.3g}",
                   "sig_asc": "yes" if mS["p"] < 0.05 else "no"})
    pd.DataFrame(t5).to_csv(outdir / "table5_mcnemar.csv", index=False)
    print(pd.DataFrame(t5).to_string(index=False))

    spine.to_csv(outdir / "predictions_controlled_merged.csv", index=False)
    with open(outdir / "all_metrics.json", "w", encoding="utf-8") as f:
        json.dump(allm, f, indent=2, default=str)

    print("\n" + "=" * 64 + "\nBLOK SIAP-TEMPEL\n" + "=" * 64)
    print("\n-- Tabel I (Overall) --")
    print("| Model | 4-class Acc | ACD-P | ACD-R | ACD F1 | ASC macro-F1 |")
    for r in t1:
        print(f"| {r['model']} | {r['acc4']} | {r['acd_p']} | {r['acd_r']} "
              f"| {r['acd_f1']} | {r['asc_macro_f1']} |")
    print(f"\nSemua tabel + predictions_controlled_merged.csv -> {outdir}")
    return allm


if __name__ == "__main__":
    main()
