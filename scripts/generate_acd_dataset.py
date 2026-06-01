"""
Generator Dataset ACD+ASC (4 kelas) — REDO penuh ACD + ASC.
COMP6885001 — NLP / ABSA E-Commerce Indonesia

Berbeda dari pipeline lama (ASC-only pada aspek yang diketahui disebut), generator
ini mengeluarkan KELIMA aspek untuk SETIAP ulasan:
  - aspek DISEBUT      -> label sentimen aslinya (positive/negative/neutral)
  - aspek TIDAK disebut -> label `tidak_disebut`  (KELAS TERSENDIRI, BUKAN negatif)

Opsi B tetap: untuk aspek BINER (pengiriman, layanan_penjual, kemasan) sampel
mentioned-neutral di-DROP dari sisi sentimen; `tidak_disebut` tetap ada untuk SEMUA aspek.

is_implicit dipertahankan pada pasangan yang disebut (untuk evaluasi ACD eksplisit/implisit);
untuk tidak_disebut di-set False.

SPLIT: per-UNIQUE-REVIEW 70/15/15 dengan MEREUSE partisi review seed-42 LAMA
(replikasi logika scripts/preprocessing.py) untuk KEDUA format (pair & flat).
Ini sekaligus memperbaiki bug kebocoran FLAT lama (yang split per-baris).

OUTPUT (semua BARU, tidak menimpa artefak lama):
  data/processed/dataset_sentence_pair_acd.csv
  data/processed/dataset_flat_acd.csv
  data/processed/splits_acd/{train,val,test}_pair.csv
  data/processed/splits_acd/{train,val,test}_flat.csv
  data/processed/splits_acd/config.json

Jalankan:  python scripts/generate_acd_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import clean_text, ASPECTS, AUXILIARY_SENTENCES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "annotated" / "annotated_results.xlsx"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = OUT_DIR / "splits_acd"
OLD_SPLITS_DIR = OUT_DIR / "splits"  # untuk verifikasi kesetaraan baris mentioned

BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY_ASPECTS = {"kualitas_produk", "harga"}
SENTIMENTS = {"positive", "negative", "neutral"}
NOT_MENTIONED = "tidak_disebut"
SEED = 42


def load_cleaned_annotation():
    """Replikasi EXACT langkah preprocessing.py s/d sebelum split."""
    df = pd.read_excel(INPUT_FILE)

    # deteksi kolom review (sama: kw review/text/ulasan/komentar/content, ambil pertama)
    review_col = next(
        (c for c in df.columns
         if any(kw in c.lower() for kw in ["review", "text", "ulasan", "komentar", "content"])),
        df.columns[0],
    )

    # map kolom aspek (sama: substring match, pilih nama terpendek)
    aspect_col_map = {}
    for asp in ASPECTS:
        cands = [c for c in df.columns if asp in c.lower()]
        if cands:
            aspect_col_map[asp] = min(cands, key=len)

    # map kolom implicit
    implicit_col_map = {}
    for asp in ASPECTS:
        cands = [c for c in df.columns if "implicit" in c.lower() and asp in c.lower()]
        if cands:
            implicit_col_map[asp] = cands[0]

    # cleaning + drop kosong (IDENTIK preprocessing.py)
    df["review_clean"] = df[review_col].apply(clean_text)
    df = df[df["review_clean"] != ""].reset_index(drop=True)
    return df, review_col, aspect_col_map, implicit_col_map


def reproduce_old_partition(df: pd.DataFrame):
    """Replikasi train/val/test review (seed 42) dari preprocessing.py."""
    unique_reviews = df["review_clean"].astype(str).unique().tolist()
    train_rev, temp_rev = train_test_split(unique_reviews, test_size=0.30, random_state=SEED)
    val_rev, test_rev = train_test_split(temp_rev, test_size=0.50, random_state=SEED)
    return set(train_rev), set(val_rev), set(test_rev)


def build_acd_rows(df, review_col, aspect_col_map, implicit_col_map):
    """Untuk SETIAP ulasan, keluarkan 5 aspek (mentioned->sentimen, none->tidak_disebut)."""
    pair_rows, flat_rows = [], []
    for _, row in df.iterrows():
        rc = row["review_clean"]
        ro = row[review_col]
        for asp in ASPECTS:
            col = aspect_col_map[asp]
            raw = row[col]
            val = str(raw).lower().strip() if pd.notna(raw) else "none"

            if val in SENTIMENTS:
                # Opsi B: drop mentioned-neutral utk aspek biner
                if asp in BINARY_ASPECTS and val == "neutral":
                    continue
                label = val
                impl = bool(row[implicit_col_map[asp]]) if asp in implicit_col_map else False
            elif val == "none" or val == "nan":
                label = NOT_MENTIONED
                impl = False
            else:
                # label tak dikenal -> perlakukan sebagai tidak disebut (defensif)
                label = NOT_MENTIONED
                impl = False

            aux = AUXILIARY_SENTENCES[asp]
            pair_rows.append({
                "sentence_a": rc,
                "sentence_b": aux,
                "text_pair": f"{rc} [SEP] {aux}",
                "aspect": asp,
                "label": label,
                "is_implicit": impl,
                "review_original": ro,
            })
            flat_rows.append({
                "review_clean": rc,
                "aspect": asp,
                "label": label,
                "is_implicit": impl,
                "review_original": ro,
            })
    return pd.DataFrame(pair_rows), pd.DataFrame(flat_rows)


def split_by_review(df_rows, train_rev, val_rev, test_rev):
    key = df_rows["sentence_a"] if "sentence_a" in df_rows.columns else df_rows["review_clean"]
    key = key.astype(str)
    return (
        df_rows[key.isin(train_rev)].reset_index(drop=True),
        df_rows[key.isin(val_rev)].reset_index(drop=True),
        df_rows[key.isin(test_rev)].reset_index(drop=True),
    )


def label_dist(df, splitname):
    out = {}
    for asp in ASPECTS:
        sub = df[df["aspect"] == asp]
        vc = sub["label"].value_counts().to_dict()
        mentioned = int(sum(v for k, v in vc.items() if k in SENTIMENTS))
        nm = int(vc.get(NOT_MENTIONED, 0))
        impl = int(sub[(sub["label"].isin(SENTIMENTS))]["is_implicit"].sum())
        out[asp] = {
            "task": "binary" if asp in BINARY_ASPECTS else "ternary",
            "positive": int(vc.get("positive", 0)),
            "negative": int(vc.get("negative", 0)),
            "neutral": int(vc.get("neutral", 0)),
            "tidak_disebut": nm,
            "mentioned": mentioned,
            "implicit_in_mentioned": impl,
            "total": int(len(sub)),
        }
    return out


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [FASE 1] Generate dataset ACD (4 kelas) ===")
    df, review_col, aspect_col_map, implicit_col_map = load_cleaned_annotation()
    print(f"Ulasan non-kosong: {len(df)}  | review_col='{review_col}'")
    print(f"aspect_col_map: {aspect_col_map}")

    train_rev, val_rev, test_rev = reproduce_old_partition(df)
    print(f"Partisi review (reuse seed42): train={len(train_rev)} val={len(val_rev)} test={len(test_rev)}")

    pair_all, flat_all = build_acd_rows(df, review_col, aspect_col_map, implicit_col_map)
    print(f"Total baris pair_acd={len(pair_all)}  flat_acd={len(flat_all)}")

    # simpan dataset penuh
    pair_all.to_csv(OUT_DIR / "dataset_sentence_pair_acd.csv", index=False, encoding="utf-8-sig")
    flat_all.to_csv(OUT_DIR / "dataset_flat_acd.csv", index=False, encoding="utf-8-sig")

    # split per-review utk KEDUA format
    tr_p, va_p, te_p = split_by_review(pair_all, train_rev, val_rev, test_rev)
    tr_f, va_f, te_f = split_by_review(flat_all, train_rev, val_rev, test_rev)
    for name, d in [("train_pair", tr_p), ("val_pair", va_p), ("test_pair", te_p),
                    ("train_flat", tr_f), ("val_flat", va_f), ("test_flat", te_f)]:
        d.to_csv(SPLITS_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")

    # ===== VERIFIKASI =====
    print("\n--- VERIFIKASI KEBOCORAN (review_original & review_clean) ---")
    def rev_sets(dp, col):
        return set(dp[col].astype(str))
    leak = {}
    for fmt, (tr, va, te), keycol in [
        ("pair", (tr_p, va_p, te_p), "review_original"),
        ("pair", (tr_p, va_p, te_p), "sentence_a"),
        ("flat", (tr_f, va_f, te_f), "review_original"),
        ("flat", (tr_f, va_f, te_f), "review_clean"),
    ]:
        s_tr, s_va, s_te = rev_sets(tr, keycol), rev_sets(va, keycol), rev_sets(te, keycol)
        tt, tv, vt = len(s_tr & s_te), len(s_tr & s_va), len(s_va & s_te)
        leak[f"{fmt}/{keycol}"] = {"train_test": tt, "train_val": tv, "val_test": vt}
        print(f"  [{fmt}/{keycol:16s}] train∩test={tt}  train∩val={tv}  val∩test={vt}")

    # verifikasi kesetaraan baris MENTIONED vs split lama (apple-to-apple)
    print("\n--- VERIFIKASI reuse partisi lama (mentioned rows == test_pair lama) ---")
    old_match = {}
    for split, new_pair in [("train", tr_p), ("val", va_p), ("test", te_p)]:
        old = pd.read_csv(OLD_SPLITS_DIR / f"{split}_pair.csv")
        old_rev = set(old["sentence_a"].astype(str))
        new_men_rev = set(new_pair[new_pair["label"].isin(SENTIMENTS)]["sentence_a"].astype(str))
        old_match[split] = {
            "old_reviews": len(old_rev),
            "new_mentioned_reviews": len(new_men_rev),
            "intersection": len(old_rev & new_men_rev),
            "only_old": len(old_rev - new_men_rev),
            "only_new": len(new_men_rev - old_rev),
        }
        print(f"  {split:5s}: old={len(old_rev)} new_mentioned={len(new_men_rev)} "
              f"∩={len(old_rev & new_men_rev)} only_old={len(old_rev-new_men_rev)} only_new={len(new_men_rev-old_rev)}")

    # distribusi label per split
    dist = {"train": label_dist(tr_p, "train"),
            "val": label_dist(va_p, "val"),
            "test": label_dist(te_p, "test")}
    print("\n--- DISTRIBUSI LABEL per aspek (TEST pair) ---")
    for asp, m in dist["test"].items():
        print(f"  {asp:18s} {m['task']:7s} pos={m['positive']:3d} neg={m['negative']:3d} "
              f"neu={m['neutral']:2d} tidak_disebut={m['tidak_disebut']:4d} "
              f"(mentioned={m['mentioned']:3d}, implisit={m['implicit_in_mentioned']:3d})  total={m['total']}")

    # ringkas none ratio
    def none_ratio(d):
        men = sum(d[a]["mentioned"] for a in ASPECTS)
        nm = sum(d[a]["tidak_disebut"] for a in ASPECTS)
        return men, nm, nm / max(men, 1)
    for sp in ["train", "val", "test"]:
        men, nm, r = none_ratio(dist[sp])
        print(f"  [{sp}] mentioned={men} tidak_disebut={nm} (none:disebut={r:.2f}:1, none%={nm/(men+nm)*100:.1f})")

    # tulis config
    config = {
        "generated_for": "ACD+ASC full (4-class, tidak_disebut)",
        "seed": SEED,
        "split_strategy": "REUSE partisi review seed-42 lama (replikasi preprocessing.py) untuk pair & flat",
        "label_space": ["negative", "neutral", "positive", "tidak_disebut"],
        "binary_aspects": sorted(BINARY_ASPECTS),
        "ternary_aspects": sorted(TERNARY_ASPECTS),
        "opsi_b": "mentioned-neutral di-drop utk aspek biner; tidak_disebut tetap utk semua aspek",
        "n_reviews": int(len(df)),
        "rows": {"pair_total": int(len(pair_all)),
                 "train_pair": int(len(tr_p)), "val_pair": int(len(va_p)), "test_pair": int(len(te_p)),
                 "train_flat": int(len(tr_f)), "val_flat": int(len(va_f)), "test_flat": int(len(te_f))},
        "leakage_check": leak,
        "reuse_old_partition_check": old_match,
        "label_distribution": dist,
    }
    with open(SPLITS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Selesai. Output di {OUT_DIR}/dataset_*_acd.csv dan {SPLITS_DIR}/")


if __name__ == "__main__":
    main()
