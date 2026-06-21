"""
Engine — TF-IDF unified sentence-pair, 4 kelas ACD+ASC (controlled comparison vs BERT).
================================================================================
PERBAIKAN UTAMA vs versi sebelumnya:
  Versi lama memuat data/processed/splits/{train,val,test}_flat.csv dan MENGASUMSIKAN
  baris `tidak_disebut` ada di sana. Asumsi itu salah: file splits/ hanya berisi
  baris aspek-disebut (~1.364 baris), sehingga ACD mentioned-F1 = 1.000 (trivial)
  dan test set hanya 293 baris, bukan 1.120.

  Engine ini memuat 7.474 pasangan PENUH (termasuk tidak_disebut) dengan urutan
  prioritas strategi data:

  STRATEGI 1 — split 4-kelas penuh yang dipakai BERT (mis. data/processed/splits_acd/).
               Menjamin baris identik dengan IndoBERT/IndoBERTweet -> McNemar valid.
  STRATEGI 2 — dataset penuh (dataset_sentence_pair.csv / dataset_flat.csv, ~7.474 baris)
               + assignment review->split diturunkan dari review_id pada splits/ lama
               (splits lama tetap mendefinisikan partisi tingkat-ulasan yang sama).
  STRATEGI 3 — fallback: rekonstruksi baris tidak_disebut dari splits/*_flat.csv
               (aspek tanpa baris pada suatu ulasan = tidak_disebut), per split,
               tanpa kebocoran antar-split.

  Strategi yang terpakai dicetak ke layar dan disimpan di metrics.json
  ("data_strategy") agar bisa diverifikasi manusia.

SPESIFIKASI YANG DIPERTAHANKAN (identik dengan pipeline BERT):
  - SATU model terpadu untuk semua aspek (bukan per-aspek).
  - Input = sentence-pair: review_clean + " " + kalimat bantu aspek
    (analog [SEP] BERT; TfidfVectorizer(lowercase=False, sublinear_tf=True)).
  - Label 4 kelas {negative, neutral, positive, tidak_disebut};
    map CSV: -1=negative, 0=neutral, 1=positive, baris tak-disebut = tidak_disebut.
  - Opsi B: baris MENTIONED-neutral di-drop untuk pengiriman/layanan_penjual/kemasan
    (train & eval). Kelas tidak_disebut dipertahankan untuk semua aspek.
  - class_weight='balanced', TANPA SMOTE (konsisten weighted-CE pada BERT).
  - Grid search f1_macro, StratifiedKFold(3), refit best, pada gabungan train+val
    (konsisten dengan prosedur Model 1/2 lama di laporan Subbab 4.2.1).
  - Evaluasi dua tingkat (rata-rata lintas-aspek, adaptive Opsi B):
      ACD: precision/recall/F1 kelas "disebut";  ASC: macro-F1 pada gold-mentioned;
      akurasi 4-kelas keseluruhan; avg macro per-aspek.
  - Output ke models/{tag}/ dan results/{tag}/ — TIDAK menimpa svm_v2/svm_acd/lr/lr_acd.

Jalankan via wrapper:
  python scripts/train_svm_sentpair.py   (models/svm_sp, results/svm_sp)
  python scripts/train_lr_sentpair.py    (models/lr_sp,  results/lr_sp)

Default quick=True (grid ringan, smoke test). Untuk hasil FINAL laporan: quick=False.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# konstanta
ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]

# HARUS identik dengan train_indobert.py — verifikasi manual bila aux di sana berubah.
AUX_SENTENCES = {
    "kualitas_produk": "bagaimana kualitas produk ini",
    "harga": "bagaimana harga produk ini",
    "pengiriman": "bagaimana pengiriman produk ini",
    "layanan_penjual": "bagaimana layanan penjual produk ini",
    "kemasan": "bagaimana kemasan produk ini",
}

BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}  # Opsi B
TERNARY_SENTIMENTS = ["negative", "neutral", "positive"]
BINARY_SENTIMENTS = ["negative", "positive"]
NOT_MENTIONED = "tidak_disebut"
ALL_CLASSES = ["negative", "neutral", "positive", NOT_MENTIONED]

SENT_MAP = {-1: "negative", 0: "neutral", 1: "positive",
            "-1": "negative", "0": "neutral", "1": "positive",
            -1.0: "negative", 0.0: "neutral", 1.0: "positive",
            "negative": "negative", "neutral": "neutral", "positive": "positive",
            "negatif": "negative", "netral": "neutral", "positif": "positive",
            NOT_MENTIONED: NOT_MENTIONED, "none": NOT_MENTIONED}

# kandidat nama kolom (auto-detect, karena skema CSV bisa sedikit berbeda)
# CATATAN: repo nyata TIDAK punya review_id; kunci ulasan = review_original (teks mentah).
REVIEW_KEY_CANDIDATES = ["review_id", "id_review", "review_index", "id", "review_original"]
COL_CANDIDATES = {
    "review_clean": ["review_clean", "text_clean", "clean_text", "review", "text"],
    "aspect": ["aspect", "aspek", "aspect_category"],
    "label": ["label", "sentiment_label", "label_4class", "label4", "sentiment"],
    "domain": ["domain", "category", "kategori", "product_category"],
    "is_implicit": ["is_implicit", "implicit", "implicit_flag"],
}

EXPECTED = {"total": 7474, "train": 5240, "val": 1114, "test": 1120,
            "test_mentioned": 301, "test_not_mentioned": 819}

SPLIT_NAMES = ["train", "val", "test"]


# utilitas
def find_col(df: pd.DataFrame, key: str, required: bool = True) -> str | None:
    for c in COL_CANDIDATES[key]:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"Kolom '{key}' tidak ditemukan; kandidat {COL_CANDIDATES[key]}; "
                       f"kolom tersedia: {list(df.columns)}")
    return None


def find_review_key(df: pd.DataFrame) -> str:
    """Kunci ulasan: prefer review_id, jatuh ke review_original (repo nyata),
    terakhir review_clean. Dipakai untuk grouping & cek kebocoran antar-split."""
    for c in REVIEW_KEY_CANDIDATES:
        if c in df.columns:
            return c
    for c in COL_CANDIDATES["review_clean"]:
        if c in df.columns:
            return c
    raise KeyError(f"Tidak ada kolom kunci ulasan; kandidat {REVIEW_KEY_CANDIDATES}; "
                   f"kolom tersedia: {list(df.columns)}")


def normalize_label(df: pd.DataFrame) -> pd.DataFrame:
    """Standardisasi -> kolom 'label' 4 kelas string {negative,neutral,positive,tidak_disebut}.
    Menangani: NaN (=tidak_disebut), numerik -1/0/1, dan string (id/en, spasi/underscore)."""
    lab_col = find_col(df, "label")

    def conv(v):
        if pd.isna(v):
            return NOT_MENTIONED
        if isinstance(v, str):
            s = v.strip().lower().replace(" ", "_")
            if s in SENT_MAP:
                return SENT_MAP[s]
            if s in ("", "nan", "none", "tidak_disebut", "tidakdisebut", "not_mentioned"):
                return NOT_MENTIONED
        if v in SENT_MAP:
            return SENT_MAP[v]
        try:
            return SENT_MAP[int(float(v))]
        except (ValueError, TypeError, KeyError):
            return None  # tandai unknown; dilaporkan di bawah

    out = df.copy()
    out["label"] = out[lab_col].map(conv)
    bad = out["label"].isna()
    if bad.any():
        uniq = sorted({repr(v) for v in df.loc[bad, lab_col].unique()})[:12]
        raise ValueError(f"Nilai label tidak dikenal pada kolom '{lab_col}': {uniq}. "
                         f"Tambahkan ke SENT_MAP bila perlu.")
    return out


def standardize(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Rename kolom ke nama kanonik + normalisasi label & aspek.
    review_id diturunkan dari kunci ulasan (review_original bila tak ada id eksplisit)."""
    df = df.copy()
    rk = find_review_key(df)
    ren = {rk: "review_id"}
    ren[find_col(df, "review_clean")] = "review_clean"
    ren[find_col(df, "aspect")] = "aspect"
    dom = find_col(df, "domain", required=False)
    imp = find_col(df, "is_implicit", required=False)
    if dom: ren[dom] = "domain"
    if imp: ren[imp] = "is_implicit"
    df = df.rename(columns=ren)
    df["review_id"] = df["review_id"].astype(str)
    if "domain" not in df.columns:
        df["domain"] = "unknown"
    if "is_implicit" not in df.columns:
        df["is_implicit"] = 0
    if verbose:
        lab_col = find_col(df, "label")
        print(f"      kunci ulasan = '{rk}' | kolom label = '{lab_col}' | "
              f"raw label uniq = {sorted(df[lab_col].dropna().unique().tolist())[:8]}"
              f"{' (+NaN)' if df[lab_col].isna().any() else ''}")
    df = normalize_label(df)
    df["aspect"] = (df["aspect"].astype(str).str.strip().str.lower()
                    .str.replace(" ", "_"))
    unknown = set(df["aspect"]) - set(ASPECTS)
    if unknown:
        raise ValueError(f"Aspek tak dikenal di data: {unknown}")
    df["is_implicit"] = pd.to_numeric(df["is_implicit"], errors="coerce").fillna(0).astype(int)
    keep = ["review_id", "aspect", "domain", "is_implicit", "review_clean", "label"]
    return df[keep]


def _read_any(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# STRATEGI 1: split penuh
def try_strategy1(root: Path) -> dict[str, pd.DataFrame] | None:
    """Cari direktori split 4-kelas penuh (yang dipakai BERT), mis. splits_acd/."""
    candidate_dirs = [
        root / "data/processed/splits_acd",
        root / "data/processed/splits_sentence_pair",
        root / "data/processed/splits_sp",
    ]
    name_patterns = ["{s}.csv", "{s}_acd.csv", "{s}_flat.csv", "{s}_sentence_pair.csv"]
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        files = {}
        for s in SPLIT_NAMES:
            for pat in name_patterns:
                p = d / pat.format(s=s)
                if p.exists():
                    files[s] = p
                    break
        if len(files) != 3:
            continue
        try:
            splits = {s: standardize(_read_any(p), verbose=(s == "train"))
                      for s, p in files.items()}
        except Exception as e:
            print(f"  [S1] {d} ditemukan tapi gagal dibaca/distandardisasi: {e}")
            continue
        total = sum(len(v) for v in splits.values())
        has_nm = all((v["label"] == NOT_MENTIONED).any() for v in splits.values())
        if has_nm and abs(total - EXPECTED["total"]) <= 30:
            print(f"  [S1] OK — memakai split penuh dari {d} (total {total} baris).")
            return splits
        print(f"  [S1] {d} ada tapi tidak valid (total={total}, ada tidak_disebut={has_nm}).")
    return None


# STRATEGI 2: dataset penuh + assignment dari splits/
def load_old_splits(root: Path) -> dict[str, pd.DataFrame] | None:
    d = root / "data/processed/splits"
    if not d.is_dir():
        return None
    out = {}
    for s in SPLIT_NAMES:
        for pat in ["{s}_flat.csv", "{s}.csv"]:
            p = d / pat.format(s=s)
            if p.exists():
                out[s] = standardize(_read_any(p))
                break
    return out if len(out) == 3 else None


def try_strategy2(root: Path) -> dict[str, pd.DataFrame] | None:
    """Dataset penuh + partisi tingkat-ulasan diturunkan dari review_id splits/ lama."""
    full_candidates = [root / "data/processed/dataset_sentence_pair.csv",
                       root / "data/processed/dataset_flat.csv"]
    full = None
    for p in full_candidates:
        if p.exists():
            try:
                df = standardize(_read_any(p))
            except Exception as e:
                print(f"  [S2] {p.name} gagal distandardisasi: {e}")
                continue
            if abs(len(df) - EXPECTED["total"]) <= 30 and (df["label"] == NOT_MENTIONED).any():
                full = df
                print(f"  [S2] Dataset penuh: {p.name} ({len(df)} baris).")
                break
            print(f"  [S2] {p.name} ada tapi tidak penuh ({len(df)} baris).")
    if full is None:
        return None

    old = load_old_splits(root)
    if old is None:
        print("  [S2] splits/ lama tidak ditemukan — tidak bisa menurunkan assignment.")
        return None

    assign = {}
    for s, df in old.items():
        for rid in df["review_id"].unique():
            if rid in assign and assign[rid] != s:
                print(f"  [S2] GAGAL: review_id {rid!r} muncul di dua split "
                      f"({assign[rid]} & {s}) — partisi lama bocor?")
                return None
            assign[rid] = s

    full_ids = set(full["review_id"].unique())
    orphan = full_ids - set(assign)
    if orphan:
        # ulasan tanpa satu pun aspek-disebut tidak muncul di splits lama -> tak
        # bisa ditempatkan secara deterministik. Lapor & gagal (pakai S1/S3).
        print(f"  [S2] GAGAL: {len(orphan)} ulasan pada dataset penuh tidak punya "
              f"assignment split (contoh: {list(orphan)[:5]}).")
        return None

    splits = {s: full[full["review_id"].map(assign) == s].reset_index(drop=True)
              for s in SPLIT_NAMES}
    print("  [S2] OK — assignment review->split diturunkan dari splits/ lama; "
          "partisi tingkat-ulasan identik.")
    return splits


# STRATEGI 3: rekonstruksi tidak_disebut
def try_strategy3(root: Path) -> dict[str, pd.DataFrame] | None:
    old = load_old_splits(root)
    if old is None:
        return None
    print("  [S3] Rekonstruksi baris tidak_disebut dari splits/*_flat.csv ...")
    out = {}
    for s, df in old.items():
        rows = [df]
        meta = (df.sort_index()
                  .groupby("review_id")
                  .agg(domain=("domain", "first"),
                       review_clean=("review_clean", "first")))
        present = df.groupby("review_id")["aspect"].apply(set)
        rec = []
        for rid, aspects_present in present.items():
            for a in ASPECTS:
                if a not in aspects_present:
                    rec.append({"review_id": rid, "aspect": a,
                                "domain": meta.loc[rid, "domain"],
                                "is_implicit": 0,
                                "review_clean": meta.loc[rid, "review_clean"],
                                "label": NOT_MENTIONED})
        rows.append(pd.DataFrame(rec))
        out[s] = pd.concat(rows, ignore_index=True)
        print(f"    {s}: {len(df)} mentioned + {len(rec)} tidak_disebut = {len(out[s])}")
    total = sum(len(v) for v in out.values())
    if abs(total - EXPECTED["total"]) > 30:
        print(f"  [S3] PERINGATAN: total {total} menyimpang dari target "
              f"{EXPECTED['total']} (>30). Dataset kanonik mungkin punya edge-case "
              f"tersendiri — lebih baik sediakan splits_acd/ (Strategi 1).")
    return out


def enrich_domain(splits: dict[str, pd.DataFrame], root: Path) -> dict[str, pd.DataFrame]:
    """Jika kolom domain tak ada di split (kasus repo nyata: splits_acd tanpa domain),
    coba bangun peta review->domain dari file lain (join via review_original/teks).
    Bila gagal, domain tetap 'unknown' (cross-domain RQ3 tak bisa dihitung sampai
    domain di-merge manual; review_id tetap disimpan agar bisa join belakangan)."""
    need = all((v["domain"] == "unknown").all() for v in splits.values())
    if not need:
        return splits
    print("  [domain] Kolom domain tak ada di split — mencari sumber peta review->domain ...")
    cand_files = [root / "data/processed/dataset_flat.csv",
                  root / "data/processed/dataset_sentence_pair.csv",
                  root / "data/annotated/annotated_results.xlsx"]
    dom_map = None
    for p in cand_files:
        if not p.exists():
            continue
        try:
            df = pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p)
        except Exception as e:
            print(f"  [domain] {p.name}: gagal dibaca ({e}); lewati.")
            continue
        dcol = next((c for c in COL_CANDIDATES["domain"] if c in df.columns), None)
        kcol = next((c for c in ["review_original", "review_clean", "text", "review"]
                     if c in df.columns), None)
        if dcol and kcol:
            dom_map = (df[[kcol, dcol]].dropna().drop_duplicates(kcol)
                       .set_index(kcol)[dcol].astype(str).to_dict())
            print(f"  [domain] Peta dibangun dari {p.name} (kunci='{kcol}', "
                  f"domain='{dcol}', {len(dom_map)} ulasan).")
            break
    if not dom_map:
        print("  [domain] PERINGATAN: tidak ada sumber domain ditemukan. Cross-domain "
              "(RQ3) TIDAK bisa dihitung dari run ini. Semua analisis lain tetap valid; "
              "review_id disimpan di predictions_test.csv agar domain bisa di-join nanti.")
        return splits
    # review_id pada split = review_original (kunci ulasan), maka join langsung
    for s in splits:
        mapped = splits[s]["review_id"].map(dom_map)
        hit = mapped.notna().mean()
        splits[s]["domain"] = mapped.fillna("unknown")
        print(f"  [domain] {s}: {hit:.0%} baris berhasil dipetakan ke domain.")
    return splits


def load_data(root: Path) -> tuple[dict[str, pd.DataFrame], str]:
    print(f"\n[1/5] Memuat data (root={root}) — urutan strategi 1 > 2 > 3:")
    for fn, name in [(try_strategy1, "S1: split 4-kelas penuh (identik BERT)"),
                     (try_strategy2, "S2: dataset penuh + assignment dari splits/ lama"),
                     (try_strategy3, "S3: rekonstruksi tidak_disebut dari splits/ lama")]:
        splits = fn(root)
        if splits is not None:
            splits = enrich_domain(splits, root)
            return splits, name
    raise FileNotFoundError(
        "Tidak ada sumber data yang bisa dipakai. Periksa bahwa salah satu ada:\n"
        "  - data/processed/splits_acd/{train,val,test}*.csv (split penuh BERT)\n"
        "  - data/processed/dataset_sentence_pair.csv / dataset_flat.csv (7.474 baris)\n"
        "  - data/processed/splits/{train,val,test}_flat.csv (mentioned-only)")


# sanity check
def sanity_check(splits: dict[str, pd.DataFrame]) -> None:
    print("\n[2/5] SANITY CHECK (sebelum Opsi B & pelatihan):")
    ok = True
    total = sum(len(v) for v in splits.values())
    print(f"  Total pasangan : {total}  (target ≈ {EXPECTED['total']})")
    for s in SPLIT_NAMES:
        n = len(splits[s])
        tgt = EXPECTED[s]
        flag = "OK" if abs(n - tgt) <= 15 else "MELESET"
        if flag != "OK": ok = False
        nm = (splits[s]["label"] == NOT_MENTIONED).sum()
        print(f"  {s:5s}: {n:5d} baris (target ≈ {tgt}) [{flag}] | "
              f"tidak_disebut {nm} ({nm/max(n,1):.0%}) | "
              f"ulasan unik {splits[s]['review_id'].nunique()}")
        if nm / max(n, 1) < 0.5:
            print(f"         GAGAL: tidak_disebut bukan mayoritas di {s}.")
            ok = False
    te = splits["test"]
    n_ment = (te["label"] != NOT_MENTIONED).sum()
    n_nm = (te["label"] == NOT_MENTIONED).sum()
    print(f"  Test mentioned={n_ment} (target ≈ {EXPECTED['test_mentioned']}), "
          f"tidak_disebut={n_nm} (target ≈ {EXPECTED['test_not_mentioned']})")
    if abs(n_ment - EXPECTED["test_mentioned"]) > 15: ok = False
    # kebocoran antar-split (tingkat ulasan)
    ids = {s: set(splits[s]["review_id"]) for s in SPLIT_NAMES}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        inter = ids[a] & ids[b]
        if inter:
            print(f"  GAGAL: kebocoran ulasan {a}∩{b} = {len(inter)}")
            ok = False
    # kolom analisis hilir terisi
    if te["domain"].isna().any() or (te["domain"] == "unknown").all():
        print("  PERINGATAN: kolom domain kosong/unknown — cross-domain tak bisa dihitung.")
    n_impl = int(((te["label"] != NOT_MENTIONED) & (te["is_implicit"] == 1)).sum())
    print(f"  Test pasangan implisit (mentioned & is_implicit=1): {n_impl} "
          f"(catatan memori proyek: 129)")
    if not ok:
        raise SystemExit("\nSANITY CHECK GAGAL — berhenti sebelum pelatihan. "
                         "Periksa pesan di atas; jangan pakai hasil run ini.")
    print("  Sanity check LOLOS.")


# Opsi B & pair
def apply_opsi_b(df: pd.DataFrame) -> pd.DataFrame:
    mask_drop = (df["aspect"].isin(BINARY_ASPECTS)) & (df["label"] == "neutral")
    n = int(mask_drop.sum())
    if n:
        print(f"  Opsi B: drop {n} baris mentioned-neutral pada aspek binary.")
    return df[~mask_drop].reset_index(drop=True)


def build_text(df: pd.DataFrame) -> pd.Series:
    return df["review_clean"].astype(str) + " " + df["aspect"].map(AUX_SENTENCES)


# model & grid
def make_search(model: str, quick: bool) -> GridSearchCV:
    if model == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", probability=False,
                  random_state=42)
        clf_grid = ({"clf__C": [1, 10], "clf__gamma": ["scale"]} if quick else
                    {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", "auto"]})
    elif model == "lr":
        # regularisasi L2 = default LogisticRegression (kwarg 'penalty' deprecated sklearn>=1.8)
        clf = LogisticRegression(class_weight="balanced",
                                 max_iter=2000, random_state=42)
        clf_grid = ({"clf__C": [0.1, 1.0]} if quick else
                    {"clf__C": [0.01, 0.1, 1.0, 10.0]})
    else:
        raise ValueError(model)
    tfidf_grid = ({"tfidf__max_features": [40000],
                   "tfidf__ngram_range": [(1, 2)],
                   "tfidf__min_df": [2]} if quick else
                  {"tfidf__max_features": [20000, 40000],
                   "tfidf__ngram_range": [(1, 1), (1, 2)],
                   "tfidf__min_df": [1, 2]})
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, sublinear_tf=True)),
        ("clf", clf),
    ])
    grid = {**tfidf_grid, **clf_grid}
    return GridSearchCV(pipe, grid, scoring="f1_macro",
                        cv=StratifiedKFold(3, shuffle=True, random_state=42),
                        n_jobs=-1, verbose=1)


# evaluasi
def effective_sentiments(aspect: str) -> list[str]:
    return BINARY_SENTIMENTS if aspect in BINARY_ASPECTS else TERNARY_SENTIMENTS


def evaluate(test: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    per_aspect, cms = {}, {}
    for a in ASPECTS:
        sub = test[test["aspect"] == a]
        gold, pred = sub["label"], sub["pred"]
        eff = effective_sentiments(a) + [NOT_MENTIONED]
        # ACD: mentioned vs tidak_disebut
        g_b = np.where(gold == NOT_MENTIONED, "nm", "mentioned")
        p_b = np.where(pred == NOT_MENTIONED, "nm", "mentioned")
        p, r, f1, _ = precision_recall_fscore_support(
            g_b, p_b, labels=["mentioned"], average=None, zero_division=0)
        # ASC: hanya gold-mentioned, label efektif aspek
        m = gold != NOT_MENTIONED
        asc = f1_score(gold[m], pred[m], labels=effective_sentiments(a),
                       average="macro", zero_division=0) if m.any() else np.nan
        macro4 = f1_score(gold, pred, labels=eff, average="macro", zero_division=0)
        per_aspect[a] = {
            "n_test": int(len(sub)), "n_mentioned": int(m.sum()),
            "task_type": "binary" if a in BINARY_ASPECTS else "ternary",
            "acd_precision": float(p[0]), "acd_recall": float(r[0]),
            "acd_mentioned_f1": float(f1[0]),
            "asc_macro_f1": float(asc), "macro_f1_4class_effective": float(macro4),
        }
        cms[a] = pd.DataFrame(confusion_matrix(gold, pred, labels=eff),
                              index=[f"gold_{c}" for c in eff],
                              columns=[f"pred_{c}" for c in eff])
    overall_acc = accuracy_score(test["label"], test["pred"])
    avg = {k: float(np.nanmean([per_aspect[a][k] for a in ASPECTS]))
           for k in ["acd_precision", "acd_recall", "acd_mentioned_f1",
                     "asc_macro_f1", "macro_f1_4class_effective"]}
    summary = pd.DataFrame(per_aspect).T.reset_index().rename(columns={"index": "aspect"})
    metrics = {
        "overall_accuracy_4class": float(overall_acc),
        "avg_acd_precision": avg["acd_precision"],
        "avg_acd_recall": avg["acd_recall"],
        "avg_acd_mentioned_f1": avg["acd_mentioned_f1"],
        "avg_asc_macro_f1": avg["asc_macro_f1"],
        "avg_macro_per_aspek": avg["macro_f1_4class_effective"],
        "per_aspect": per_aspect,
    }
    return metrics, summary, cms


# main
def main(model: str = "svm", tag: str = "svm_sp", quick: bool = True,
         root: str | Path | None = None) -> dict:
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    print(f"{'='*64}\nEngine TF-IDF unified sentence-pair | model={model} tag={tag} "
          f"quick={quick}\n{'='*64}")

    splits, strategy = load_data(root)
    sanity_check(splits)

    print("\n[3/5] Opsi B + konstruksi sentence-pair:")
    train = apply_opsi_b(pd.concat([splits["train"], splits["val"]],
                                   ignore_index=True))  # train+val utk grid (3-fold CV)
    test = apply_opsi_b(splits["test"])
    train["text"] = build_text(train)
    test["text"] = build_text(test)
    print(f"  Train+val (setelah Opsi B): {len(train)} | Test: {len(test)}")
    print(f"  Distribusi label train+val: {train['label'].value_counts().to_dict()}")
    print(f"  Distribusi label test     : {test['label'].value_counts().to_dict()}")

    print("\n[4/5] Grid search (StratifiedKFold(3), f1_macro, refit best):")
    search = make_search(model, quick)
    search.fit(train["text"], train["label"])
    best = search.best_estimator_
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV f1_macro: {search.best_score_:.4f}")

    test = test.copy()
    test["pred"] = best.predict(test["text"])
    if model == "lr":
        proba = best.predict_proba(test["text"])
        test["pred_proba"] = proba.max(axis=1)
    else:
        test["pred_proba"] = np.nan  # SVC probability=False (kecepatan)

    print("\n[5/5] Evaluasi dua tingkat (adaptive, rata-rata lintas-aspek):")
    metrics, summary, cms = evaluate(test)
    metrics["data_strategy"] = strategy
    metrics["best_params"] = {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in search.best_params_.items()}
    metrics["best_cv_f1_macro"] = float(search.best_score_)
    metrics["quick"] = quick

    # GUARD: ACD F1=1.000 di semua aspek = bug tidak_disebut hilang
    f1s = [metrics["per_aspect"][a]["acd_mentioned_f1"] for a in ASPECTS]
    if all(f >= 0.9999 for f in f1s):
        raise SystemExit("GAGAL: ACD mentioned-F1 = 1.000 di semua aspek — kelas "
                         "tidak_disebut masih hilang. Hasil run ini tidak valid.")

    print(summary.to_string(index=False))

    model_dir = root / "models" / tag
    result_dir = root / "results" / tag
    cm_dir = result_dir / "confusion_matrices"
    for d in (model_dir, cm_dir):
        d.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, model_dir / "model.pkl")
    with open(result_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    summary.to_csv(result_dir / "summary.csv", index=False)
    for a, cm in cms.items():
        cm.to_csv(cm_dir / f"{a}.csv")
    pred_cols = ["review_id", "aspect", "domain", "is_implicit",
                 "review_clean", "label", "pred", "pred_proba"]
    test[pred_cols].rename(columns={"label": "gold"}).to_csv(
        result_dir / "predictions_test.csv", index=False)

    print(f"\n  Model   -> {model_dir/'model.pkl'}")
    print(f"  Metrics -> {result_dir/'metrics.json'}")
    print(f"  Preds   -> {result_dir/'predictions_test.csv'}")
    print(f"\n{'-'*64}\n  Baris untuk Tabel 4.1 ({tag}):")
    print(f"    | {metrics['overall_accuracy_4class']:.3f} "
          f"| {metrics['avg_acd_precision']:.3f} "
          f"| {metrics['avg_acd_recall']:.3f} "
          f"| {metrics['avg_acd_mentioned_f1']:.3f} "
          f"| {metrics['avg_asc_macro_f1']:.3f} |")
    print(f"  (Akurasi 4-kelas | ACD-P | ACD-R | ACD mentioned-F1 | ASC macro-F1)")
    print(f"  [data: {strategy}]\n{'-'*64}")
    return metrics


if __name__ == "__main__":
    main(model="svm", tag="svm_sp", quick=False)
