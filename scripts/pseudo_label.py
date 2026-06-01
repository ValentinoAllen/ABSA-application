"""
Pseudo-Labeling: Ekspansi Dataset (v2 — methodologically sound)
COMP6885001 — Natural Language Processing

Strategi:
  1. Split anotasi manual DULU jadi train/val/test (70/15/15).
  2. Pseudo-label review yang belum dianotasi dari full_dataset.csv
     menggunakan model LR + SVM v2 yang sudah dilatih, dengan
     filter cross-model agreement + per-aspect confidence threshold.
  3. Pseudo-label HANYA ditambahkan ke train. Val dan test tetap
     dari anotasi manual murni (tidak terkontaminasi).
  4. Catat metadata di splits_augmented/config.json untuk reproducibility.

Output:
  data/processed/splits_augmented/train_flat.csv   (manual + pseudo)
  data/processed/splits_augmented/val_flat.csv     (manual only)
  data/processed/splits_augmented/test_flat.csv    (manual only)
  data/processed/splits_augmented/config.json
  data/processed/splits_augmented/pseudo_label_log.csv

Dengan setup ini, semua F1 yang dilaporkan di Bab 4 diukur di
test set anotasi manusia — fair comparison dengan literatur dan
dengan model lain.
"""

import json
import re
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

try:
    import emoji
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "emoji", "-q"])
    import emoji


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
TERNARY_ASPECTS = {"kualitas_produk", "harga"}
BINARY_ASPECTS  = {"pengiriman", "layanan_penjual", "kemasan"}

# Per-aspect threshold + aggregation mode.
#
# Aspek RELIABLE (F1 > 0.85): pakai MIN aggregation — minta kedua model
#   sama-sama confident. Lebih konservatif, kualitas tinggi.
# Aspek WEAK (F1 < 0.70): pakai MAX aggregation — cukup satu model confident.
#   Cross-model agreement tetap wajib sebagai gate utama, jadi noise tetap
#   ter-filter walau pakai MAX.
#
# Threshold dikalibrasi via tuning empiris pada full_dataset.csv supaya
# semua aspek menerima pseudo-label dalam jumlah yang berarti (>50 baris).
ASPECT_CONFIG = {
    # aspect              threshold  aggregation   rasionalisasi
    "kualitas_produk": {"thresh": 0.85, "agg": "max"},  # F1 0.69, weak
    "harga":           {"thresh": 0.80, "agg": "max"},  # F1 0.50, very weak + underrep
    "pengiriman":      {"thresh": 0.85, "agg": "min"},  # F1 0.93, reliable
    "layanan_penjual": {"thresh": 0.85, "agg": "min"},  # F1 0.94, reliable
    "kemasan":         {"thresh": 0.85, "agg": "min"},  # F1 0.88, reliable
}

SKIP_NEUTRAL_FOR_TERNARY = True   # neutral di TF-IDF model = error-prone
RANDOM_STATE = 42

DATA_DIR   = Path("data/processed")
SPLITS_DIR = DATA_DIR / "splits_augmented"
LR_DIR     = Path("models/lr")
SVM_DIR    = Path("models/svm_v2")

SENTIMENT_NAME  = {-1: "negative", 0: "neutral", 1: "positive"}
SENTIMENT_LABEL = {"negative": -1, "neutral": 0, "positive": 1}

FLAT_COLS = [
    "review_original", "review_clean", "aspect",
    "sentiment", "sentiment_label", "is_implicit",
]

SPLITS_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# TEXT PREPROCESSING (disalin dari preprocessing.py untuk konsistensi)
# ──────────────────────────────────────────────────────────────────────────────
SLANG_DICT = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "ngga": "tidak",
    "nggak": "tidak", "enggak": "tidak", "g": "tidak",
    "udh": "sudah", "udah": "sudah", "dah": "sudah",
    "blm": "belum", "blum": "belum",
    "lg": "lagi", "lgi": "lagi",
    "yg": "yang", "dgn": "dengan", "dg": "dengan",
    "dr": "dari", "utk": "untuk", "tuk": "untuk",
    "bs": "bisa", "bsa": "bisa",
    "td": "tadi", "tp": "tapi", "tpi": "tapi",
    "krn": "karena", "karna": "karena",
    "jg": "juga", "jga": "juga",
    "aja": "saja", "aj": "saja",
    "sm": "sama", "ama": "sama",
    "sdh": "sudah",
    "msh": "masih", "masi": "masih",
    "bgt": "banget", "bngt": "banget", "bnget": "banget",
    "klo": "kalau", "kalo": "kalau", "klau": "kalau",
    "emg": "memang", "emang": "memang",
    "hrs": "harus",
    "skrg": "sekarang", "skrang": "sekarang",
    "tmn": "teman", "tmen": "teman",
    "org": "orang",
    "ny": "nya",
    "sy": "saya",
    "gw": "saya", "gue": "saya",
    "lo": "kamu", "lu": "kamu",
    "nih": "ini", "neh": "ini",
    "tuh": "itu",
    "dpt": "dapat", "dapet": "dapat",
    "mo": "mau",
    "cepet": "cepat", "cpt": "cepat",
    "lmbt": "lambat",
    "brg": "barang",
    "hg": "harga", "hrg": "harga",
    "ongkir": "ongkos kirim",
    "seller": "penjual",
    "kemas": "kemasan", "packing": "kemasan", "pack": "kemasan",
    "mantap": "bagus", "mantul": "bagus", "keren": "bagus",
    "jelek": "buruk", "ancur": "rusak",
    "ori": "original", "orisinil": "original",
    "kw": "tiruan",
    "mrah": "murah",
    "mhl": "mahal",
    "ssuai": "sesuai",
    "desc": "deskripsi",
    "recomended": "direkomendasikan", "recommended": "direkomendasikan",
    "rekomen": "direkomendasikan",
    "komplain": "keluhan", "complain": "keluhan",
    "respon": "respons", "fast respon": "respons cepat",
    "telat": "terlambat", "terlat": "terlambat",
    "peyok": "penyok",
    "bgus": "bagus", "bgs": "bagus",
    "ok": "oke", "okay": "oke",
    "thx": "terima kasih", "makasih": "terima kasih", "mksh": "terima kasih",
    "tq": "terima kasih", "thanks": "terima kasih",
}


def extract_emojis(text: str) -> str:
    output = []
    for char in text:
        if char in emoji.EMOJI_DATA:
            name = emoji.EMOJI_DATA[char].get("en", "")
            name = re.sub(r"[^a-zA-Z ]", "", name).strip().lower()
            if name:
                output.append(" " + name + " ")
        else:
            output.append(char)
    return re.sub(r" +", " ", "".join(output)).strip()


def reduce_repeated_chars(text: str) -> str:
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def normalize_slang(text: str) -> str:
    tokens = text.split()
    return " ".join(SLANG_DICT.get(tok, tok) for tok in tokens)


def clean_text(text: str) -> str:
    if not isinstance(text, str) or text.strip() == "":
        return ""
    text = text.lower()
    text = extract_emojis(text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = reduce_repeated_chars(text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = normalize_slang(text)
    return text


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — Split manual annotation dulu (per-review, bukan per-row)
# ──────────────────────────────────────────────────────────────────────────────
def split_manual_by_review(flat_df: pd.DataFrame, seed: int = RANDOM_STATE):
    """
    Split manual annotations by UNIQUE REVIEW (not by row).
    Penting: satu review punya multiple baris (1 per aspek). Kalau kita split
    per baris, review yang sama bisa muncul di train DAN test → leakage.

    Strategi stratifikasi:
      Untuk tiap review, ambil dominant sentiment dari aspek-aspeknya
      sebagai strat key (proxy untuk distribusi sentiment).
    """
    # Aggregate per review_original
    review_keys = flat_df["review_original"].astype(str).str.strip().unique()

    # Buat strat key per review = dominant sentiment across aspects
    strat_map = {}
    for rev in review_keys:
        sentiments = flat_df.loc[
            flat_df["review_original"].astype(str).str.strip() == rev,
            "sentiment_label",
        ].tolist()
        # Mode (most common); ties broken by argmax
        if len(sentiments) == 0:
            strat_map[rev] = 0
        else:
            vals, counts = np.unique(sentiments, return_counts=True)
            strat_map[rev] = int(vals[np.argmax(counts)])

    review_df = pd.DataFrame({
        "review_original": review_keys,
        "strat": [strat_map[r] for r in review_keys],
    })

    # 70/15/15 split per review, stratified by dominant sentiment
    train_rev, temp_rev = train_test_split(
        review_df, test_size=0.30,
        random_state=seed, stratify=review_df["strat"],
    )
    val_rev, test_rev = train_test_split(
        temp_rev, test_size=0.50,
        random_state=seed, stratify=temp_rev["strat"],
    )

    train_set = set(train_rev["review_original"])
    val_set   = set(val_rev["review_original"])
    test_set  = set(test_rev["review_original"])

    # Map kembali ke flat rows
    norm_keys = flat_df["review_original"].astype(str).str.strip()
    train_df = flat_df[norm_keys.isin(train_set)].copy().reset_index(drop=True)
    val_df   = flat_df[norm_keys.isin(val_set)  ].copy().reset_index(drop=True)
    test_df  = flat_df[norm_keys.isin(test_set) ].copy().reset_index(drop=True)

    # Sanity check: no review overlap between splits
    assert len(train_set & val_set)  == 0, "Leakage: train ∩ val"
    assert len(train_set & test_set) == 0, "Leakage: train ∩ test"
    assert len(val_set   & test_set) == 0, "Leakage: val ∩ test"

    return train_df, val_df, test_df, (train_set, val_set, test_set)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Verify LR label decoding
# ──────────────────────────────────────────────────────────────────────────────
def build_lr_decoder(lr_model, aspect: str) -> dict:
    """
    LR Pipeline kemungkinan dilatih di-encode oleh LabelEncoder.
    `lr_model.classes_` mengembalikan encoded class indices (0, 1, 2 atau 0, 1).
    Kita harus mapping encoded → raw label (-1, 0, 1).

    LabelEncoder mengurutkan label asli secara alfabetis / numerik. Untuk
    label numerik -1, 0, 1 → urutan: -1, 0, 1 → encoded 0, 1, 2.
    Untuk binary (-1, 1) → encoded 0, 1.

    Karena kita tidak menyimpan LabelEncoder secara eksplisit, kita
    rekonstruksi mapping berdasarkan jumlah kelas. Asumsi ini valid kalau
    train_lr.py memakai sklearn LabelEncoder default — yang akan kita
    verifikasi via assertion saat runtime.
    """
    n_classes = len(lr_model.classes_)
    if aspect in TERNARY_ASPECTS:
        assert n_classes == 3, (
            f"Aspek {aspect} di-config ternary tapi LR punya {n_classes} kelas. "
            f"Cek apakah training LR memakai 3 kelas untuk aspek ini."
        )
        return {0: -1, 1: 0, 2: 1}
    else:
        assert n_classes == 2, (
            f"Aspek {aspect} di-config binary tapi LR punya {n_classes} kelas."
        )
        return {0: -1, 1: 1}


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Generate pseudo labels with cross-model agreement
# ──────────────────────────────────────────────────────────────────────────────
def generate_pseudo_labels(
    new_df: pd.DataFrame,
    lr_models: dict,
    svm_models: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
        pseudo_rows  : DataFrame with accepted pseudo-labels (flat format)
        stats_rows   : DataFrame logging per-aspect acceptance stats
    """
    X_new = new_df["review_clean"].tolist()
    pseudo_rows = []
    stats_rows = []

    print("\nGenerasi pseudo-label per aspek:")
    print("─" * 86)
    print(f"{'aspek':<18} {'agg':>4} {'thresh':>7} {'agree':>7} {'conf':>7} "
          f"{'accepted':>9} {'pos':>5} {'neg':>5} {'neu':>5}")
    print("─" * 86)

    for aspect in ASPECTS:
        cfg       = ASPECT_CONFIG[aspect]
        threshold = cfg["thresh"]
        agg_mode  = cfg["agg"]
        lr_model  = lr_models[aspect]
        svm_model = svm_models[aspect]
        lr_decode = build_lr_decoder(lr_model, aspect)

        # LR inference
        lr_proba      = lr_model.predict_proba(X_new)
        lr_enc_preds  = lr_model.classes_[lr_proba.argmax(axis=1)]
        lr_max_probs  = lr_proba.max(axis=1)
        lr_raw_labels = np.array([lr_decode[int(e)] for e in lr_enc_preds])

        # SVM inference (SVM v2 dilatih dengan raw labels -1/0/1 atau -1/1,
        # tidak butuh decoding)
        svm_proba     = svm_model.predict_proba(X_new)
        svm_preds_raw = svm_model.classes_[svm_proba.argmax(axis=1)]
        svm_max_probs = svm_proba.max(axis=1)

        # Cross-model agreement — selalu dipakai sebagai gate utama
        agree = lr_raw_labels == svm_preds_raw.astype(int)

        # Confidence aggregation per aspek:
        #   MIN  → reliable aspect, minta kedua model confident
        #   MAX  → weak aspect, satu model confident cukup (agreement = gate)
        if agg_mode == "min":
            joint_conf = np.minimum(lr_max_probs, svm_max_probs)
        elif agg_mode == "max":
            joint_conf = np.maximum(lr_max_probs, svm_max_probs)
        else:
            raise ValueError(f"Unknown agg mode '{agg_mode}' for {aspect}")
        conf_mask = joint_conf >= threshold

        # Skip neutral untuk ternary aspect (TF-IDF buruk di neutral)
        if SKIP_NEUTRAL_FOR_TERNARY and aspect in TERNARY_ASPECTS:
            not_neutral = lr_raw_labels != 0
        else:
            not_neutral = np.ones(len(lr_raw_labels), dtype=bool)

        mask = agree & conf_mask & not_neutral
        accepted_idx = np.where(mask)[0]

        # Distribusi label diterima
        accepted_labels = lr_raw_labels[accepted_idx]
        n_pos = int((accepted_labels == 1).sum())
        n_neg = int((accepted_labels == -1).sum())
        n_neu = int((accepted_labels == 0).sum())

        print(f"{aspect:<18} {agg_mode:>4} {threshold:>7.2f} "
              f"{int(agree.sum()):>7} {int(conf_mask.sum()):>7} "
              f"{len(accepted_idx):>9} {n_pos:>5} {n_neg:>5} {n_neu:>5}")

        for i in accepted_idx:
            label = int(lr_raw_labels[i])
            pseudo_rows.append({
                "review_original": new_df.loc[i, "review"],
                "review_clean":    new_df.loc[i, "review_clean"],
                "aspect":          aspect,
                "sentiment":       SENTIMENT_NAME[label],
                "sentiment_label": label,
                "is_implicit":     False,
            })

        stats_rows.append({
            "aspect": aspect,
            "threshold": threshold,
            "aggregation": agg_mode,
            "n_candidate": len(X_new),
            "n_agree": int(agree.sum()),
            "n_conf": int(conf_mask.sum()),
            "n_accepted": len(accepted_idx),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_neu": n_neu,
        })

    print("─" * 86)
    return pd.DataFrame(pseudo_rows), pd.DataFrame(stats_rows)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Dedup pseudo rows that overlap with manual val/test reviews
# ──────────────────────────────────────────────────────────────────────────────
def filter_pseudo_against_holdouts(
    pseudo_df: pd.DataFrame,
    val_reviews: set,
    test_reviews: set,
) -> pd.DataFrame:
    """
    Pseudo-label dibuat dari full_dataset minus annotated_keys.
    Tapi defensive: filter ulang supaya review_original di pseudo tidak
    overlap dengan val/test manual sama sekali.
    """
    if len(pseudo_df) == 0:
        return pseudo_df
    keys = pseudo_df["review_original"].astype(str).str.strip()
    holdouts = val_reviews | test_reviews
    keep = ~keys.isin(holdouts)
    removed = (~keep).sum()
    if removed > 0:
        print(f"  ⚠ Filtered out {removed} pseudo rows overlapping val/test.")
    return pseudo_df[keep].reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 78)
    print("  Pseudo-Labeling v2 — Manual-only holdout, augmented train")
    print("=" * 78)

    # ── Load data ────────────────────────────────────────────────────────────
    full_df = pd.read_csv(DATA_DIR / "full_dataset.csv")
    flat_df = pd.read_csv(DATA_DIR / "dataset_flat.csv")
    flat_df.columns = [c.lower().strip() for c in flat_df.columns]

    # Validasi kolom flat
    missing = [c for c in FLAT_COLS if c not in flat_df.columns]
    if missing:
        raise ValueError(f"Kolom hilang di dataset_flat.csv: {missing}")

    print(f"\nfull_dataset.csv  : {len(full_df):>5} baris (raw reviews)")
    print(f"dataset_flat.csv  : {len(flat_df):>5} baris flat ("
          f"{flat_df['review_original'].nunique()} unique reviews manual)")

    # ── Step 1: Split manual SEKARANG ────────────────────────────────────────
    print("\n[1/4] Stratified split anotasi manual (per-review, 70/15/15)...")
    train_manual, val_manual, test_manual, (train_revs, val_revs, test_revs) = \
        split_manual_by_review(flat_df)

    print(f"  train_manual : {len(train_manual):>5} baris  "
          f"({len(train_revs):>4} unique reviews)")
    print(f"  val_manual   : {len(val_manual):>5} baris  "
          f"({len(val_revs):>4} unique reviews)")
    print(f"  test_manual  : {len(test_manual):>5} baris  "
          f"({len(test_revs):>4} unique reviews)")

    # ── Step 2: Identifikasi review untuk pseudo-label ───────────────────────
    annotated_keys = set(
        flat_df["review_original"].astype(str).str.strip().str.lower()
    )
    full_df["_key"] = full_df["review"].astype(str).str.strip().str.lower()
    new_df = (
        full_df[~full_df["_key"].isin(annotated_keys)]
        .drop_duplicates(subset=["_key"])
        .reset_index(drop=True)
    )
    print(f"\n[2/4] Kandidat pseudo-label : {len(new_df)} unique reviews")

    if len(new_df) == 0:
        print("Tidak ada review baru. Hanya menyimpan split manual.")
        _save_splits(train_manual, val_manual, test_manual,
                     pseudo_df=pd.DataFrame(columns=FLAT_COLS),
                     stats_df=pd.DataFrame())
        return

    # Preprocessing teks
    print("       Cleaning text...")
    new_df["review_clean"] = new_df["review"].astype(str).apply(clean_text)
    # Drop yang kosong setelah cleaning
    new_df = new_df[new_df["review_clean"].str.len() > 0].reset_index(drop=True)
    print(f"       Setelah cleaning  : {len(new_df)} reviews")

    # ── Step 3: Load models & generate pseudo labels ─────────────────────────
    print("\n[3/4] Loading models LR + SVM v2...")
    lr_models  = {asp: joblib.load(LR_DIR  / f"{asp}_lr.pkl")  for asp in ASPECTS}
    svm_models = {asp: joblib.load(SVM_DIR / f"{asp}_svm.pkl") for asp in ASPECTS}

    pseudo_df, stats_df = generate_pseudo_labels(new_df, lr_models, svm_models)
    print(f"\n  Total raw pseudo-label : {len(pseudo_df)} baris")

    # Defensive dedup against val/test (should be 0 by construction)
    val_keys_norm  = {r.strip() for r in val_revs}
    test_keys_norm = {r.strip() for r in test_revs}
    pseudo_df = filter_pseudo_against_holdouts(
        pseudo_df, val_keys_norm, test_keys_norm,
    )
    print(f"  Final pseudo-label     : {len(pseudo_df)} baris")

    if len(pseudo_df) == 0:
        print("  ⚠ Tidak ada pseudo-label lolos filter. Turunkan threshold.")
        _save_splits(train_manual, val_manual, test_manual,
                     pseudo_df=pseudo_df, stats_df=stats_df)
        return

    # ── Step 4: Gabung train_manual + pseudo, simpan splits ──────────────────
    print("\n[4/4] Menggabungkan train_manual + pseudo, menyimpan splits...")
    train_aug = pd.concat(
        [train_manual[FLAT_COLS], pseudo_df[FLAT_COLS]],
        ignore_index=True,
    ).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    _save_splits(train_aug, val_manual, test_manual,
                 pseudo_df=pseudo_df, stats_df=stats_df)


# ──────────────────────────────────────────────────────────────────────────────
# Save splits + metadata
# ──────────────────────────────────────────────────────────────────────────────
def _save_splits(train_df, val_df, test_df, pseudo_df, stats_df):
    out_files = {}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = SPLITS_DIR / f"{name}_flat.csv"
        df[FLAT_COLS].to_csv(path, index=False)
        out_files[name] = str(path)

    # Stats per aspek
    if len(stats_df) > 0:
        stats_df.to_csv(SPLITS_DIR / "pseudo_label_log.csv", index=False)

    # Distribusi train_aug per aspek × sentiment
    if "aspect" in train_df.columns:
        dist = (
            train_df.groupby(["aspect", "sentiment"])
            .size()
            .unstack(fill_value=0)
        )
        print("\nDistribusi train (manual + pseudo) per aspek × sentiment:")
        print(dist.to_string())

    # Config / reproducibility metadata
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "aspect_config": ASPECT_CONFIG,
        "skip_neutral_for_ternary": SKIP_NEUTRAL_FOR_TERNARY,
        "ternary_aspects": sorted(TERNARY_ASPECTS),
        "binary_aspects":  sorted(BINARY_ASPECTS),
        "splits_summary": {
            "train_total_rows": int(len(train_df)),
            "train_manual_rows": int(len(train_df) - len(pseudo_df)),
            "train_pseudo_rows": int(len(pseudo_df)),
            "val_rows":  int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "notes": (
            "Pseudo-label dihasilkan via cross-model agreement (LR ∩ SVM v2). "
            "Aggregation confidence per aspek: MIN untuk aspek reliable "
            "(pengiriman, layanan_penjual, kemasan; minta dua model sama-sama "
            "confident); MAX untuk aspek lemah (kualitas_produk, harga; "
            "cukup satu model confident karena agreement sudah jadi gate). "
            "Val dan test set TIDAK mengandung pseudo-label — keduanya murni "
            "anotasi manual untuk evaluasi yang fair."
        ),
    }
    with open(SPLITS_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 78)
    print("  Selesai. Output:")
    for name, path in out_files.items():
        n = len(pd.read_csv(path))
        print(f"    {name:<5} : {path}  ({n} baris)")
    print(f"    config: {SPLITS_DIR / 'config.json'}")
    print(f"    log   : {SPLITS_DIR / 'pseudo_label_log.csv'}")
    print("=" * 78)


if __name__ == "__main__":
    main()