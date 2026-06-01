"""
Preprocessing Pipeline — ABSA E-Commerce Indonesia
Project: Aspect-Based Sentiment Analysis Tokopedia Reviews
NIM: 2802436156 (Allen) & 2802435752 (Michael)

Langkah:
1. Load & validasi data anotasi
2. Text cleaning (regex, emoji, karakter berulang)
3. Slang normalization (IndoCollex)
4. Normalisasi slang (IndoCollex) — stemming dinonaktifkan, lihat catatan
5. Reshape ke format sentence-pair (untuk IndoBERT/IndoBERTweet)
6. Reshape ke format flat (untuk SVM/LR)
7. Export ke data/processed/

CATATAN IMPORT:
  Modul ini AMAN di-import (mis. aplikasi Streamlit memakai `preprocess_text`).
  Meng-import TIDAK menjalankan pipeline, tidak membaca/menulis file, dan tidak
  mencetak apa pun. Seluruh pipeline eksekusi ada di blok `if __name__ == "__main__"`.
  Jalankan `python scripts/preprocessing.py` untuk mereproduksi output di data/processed/.
"""

import pandas as pd
import numpy as np
import re
import os
import json
from pathlib import Path

# ── Install dependencies jika belum ada ──────────────────────────────────────
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

# Sastrawi dihapus — tidak kompatibel Python 3.12+ (lihat stemmer rule-based di bawah)

try:
    import emoji
except ImportError:
    print("Installing emoji...")
    install("emoji")
    import emoji

from sklearn.model_selection import train_test_split

# ── Konfigurasi ───────────────────────────────────────────────────────────────
INPUT_FILE   = "data/annotated/annotated_results.xlsx"
OUTPUT_DIR   = Path("data/processed")

ASPECTS = [
    "kualitas_produk",
    "harga",
    "pengiriman",
    "layanan_penjual",
    "kemasan",
]

# Label mapping sentimen → integer (untuk training)
SENTIMENT_MAP = {
    "positive": 1,
    "negative": -1,
    "neutral":  0,
}

# Auxiliary sentences per aspek (sentence-pair format untuk BERT)
# Format: "Bagaimana {aspek} produk ini?"
AUXILIARY_SENTENCES = {
    "kualitas_produk": "Bagaimana kualitas produk ini?",
    "harga":           "Bagaimana harga produk ini?",
    "pengiriman":      "Bagaimana pengiriman produk ini?",
    "layanan_penjual": "Bagaimana layanan penjual produk ini?",
    "kemasan":         "Bagaimana kemasan produk ini?",
}

# ── IndoCollex Slang Dictionary ───────────────────────────────────────────────
# Subset kosakata slang e-commerce Indonesia paling umum
# Source: IndoCollex (Wibowo et al., 2021) + tambahan domain e-commerce
SLANG_DICT = {
    # Umum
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
    "sdh": "sudah", "sdh": "sudah",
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
    "beli": "beli",
    "dpt": "dapat", "dapet": "dapat",
    "mau": "mau", "mo": "mau",
    "cepet": "cepat", "cpt": "cepat",
    "lmbt": "lambat", "lama": "lama",
    "brg": "barang",
    "hg": "harga", "hrg": "harga",
    "ongkir": "ongkos kirim",
    "penjual": "penjual", "seller": "penjual",
    "kemas": "kemasan", "packing": "kemasan", "pack": "kemasan",
    "mantap": "bagus", "mantul": "bagus", "keren": "bagus",
    "jelek": "buruk", "ancur": "rusak", "rusak": "rusak",
    "ori": "original", "orisinil": "original",
    "kw": "tiruan",
    "murah": "murah", "mrah": "murah",
    "mahal": "mahal", "mhl": "mahal",
    "sesuai": "sesuai", "ssuai": "sesuai",
    "deskripsi": "deskripsi", "desc": "deskripsi",
    "foto": "foto", "gambar": "gambar",
    "recomended": "direkomendasikan", "recommended": "direkomendasikan",
    "rekomen": "direkomendasikan",
    "komplain": "keluhan", "complain": "keluhan",
    "respon": "respons", "fast respon": "respons cepat",
    "ramah": "ramah",
    "telat": "terlambat", "terlat": "terlambat",
    "bocor": "bocor", "peyok": "penyok", "lecet": "lecet",
    "bagus": "bagus", "bgus": "bagus", "bgs": "bagus",
    "ok": "oke", "okay": "oke",
    "thx": "terima kasih", "makasih": "terima kasih", "mksh": "terima kasih",
    "tq": "terima kasih", "thanks": "terima kasih",
}

# -- Stemmer: rule-based (kompatibel semua versi Python) --
# Sastrawi tidak kompatibel dengan Python 3.12+ (output karakter terpisah spasi)
# Rule-based suffix+prefix stripping cukup untuk ekstraksi fitur TF-IDF
# (Banner "Stemming dinonaktifkan…" dicetak saat dijalankan langsung, di blok __main__.)
SASTRAWI_OK = False

# Stemming dinonaktifkan: Sastrawi tidak kompatibel Python 3.12+, rule-based
# terlalu agresif untuk kosakata domain e-commerce (misal "pengiriman" -> "irim").
# Untuk TF-IDF ABSA, normalisasi slang sudah cukup sebagai pengganti stemming.
def stem(text):
    return text  # no-op: teks sudah cukup dinormalisasi via slang dict
# ── Fungsi Preprocessing ──────────────────────────────────────────────────────

def extract_emojis(text: str) -> str:
    """Ganti emoji dengan nama teks, karakter biasa tetap bergabung."""
    output = []
    i = 0
    while i < len(text):
        char = text[i]
        if char in emoji.EMOJI_DATA:
            name = emoji.EMOJI_DATA[char].get("en", "")
            name = re.sub(r"[^a-zA-Z ]", "", name).strip().lower()
            if name:
                output.append(" " + name + " ")
        else:
            output.append(char)
        i += 1
    # Gabungkan dan bersihkan spasi ganda
    return re.sub(r" +", " ", "".join(output)).strip()

def reduce_repeated_chars(text: str) -> str:
    """Reduksi karakter berulang: 'bagusss' → 'bagus', 'hahahaha' → 'haha'."""
    # Maks 2 karakter berulang
    return re.sub(r'(.)\1{2,}', r'\1\1', text)

def normalize_slang(text: str, slang_dict: dict) -> str:
    """Normalisasi slang kata per kata."""
    tokens = text.split()
    normalized = [slang_dict.get(tok, tok) for tok in tokens]
    return " ".join(normalized)

def clean_text(text: str) -> str:
    """Pipeline cleaning lengkap."""
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Ekstrak emoji → token teks
    text = extract_emojis(text)

    # 3. Hapus URL
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # 4. Hapus mention & hashtag
    text = re.sub(r'@\w+|#\w+', '', text)

    # 5. Hapus karakter non-alfanumerik kecuali spasi
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    # 6. Reduksi karakter berulang
    text = reduce_repeated_chars(text)

    # 7. Normalisasi whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # 8. Normalisasi slang
    text = normalize_slang(text, SLANG_DICT)

    # 9. Stemming
    text = stem(text)

    return text

# Nama publik yang dipakai aplikasi inferensi (absa_app/.../text_preprocessing.py
# meng-import `preprocess_text`). Alias ke clean_text supaya preprocessing saat
# inferensi IDENTIK dengan saat training. Tidak mengubah logika apa pun.
preprocess_text = clean_text


def stratified_split(df_in, stratify_col, seed=42):
    """Split 70/15/15 dengan stratifikasi.

    Kelas dengan sampel sangat sedikit (< 6) dipisah dulu,
    dibagi manual ke train/val/test, lalu digabung kembali.
    Ini mencegah ValueError saat sklearn tidak bisa stratify.
    """
    strat_key = df_in[stratify_col]
    counts = strat_key.value_counts()

    # Pisahkan kelas "normal" (>= 6) dan kelas "kecil" (< 6)
    normal_keys = counts[counts >= 6].index
    small_keys  = counts[counts < 6].index

    df_normal = df_in[strat_key.isin(normal_keys)].copy()
    df_small  = df_in[strat_key.isin(small_keys)].copy()

    if len(small_keys) > 0:
        print(f"  ⚠️  Kelas dengan sampel sedikit (fallback non-stratified): "
              f"{list(small_keys)}")

    # Split normal dengan stratifikasi
    train_n, temp_n = train_test_split(
        df_normal, test_size=0.30, random_state=seed,
        stratify=df_normal[stratify_col]
    )
    val_n, test_n = train_test_split(
        temp_n, test_size=0.50, random_state=seed,
        stratify=temp_n[stratify_col]
    )

    # Split kelas kecil tanpa stratifikasi (random)
    if len(df_small) > 0:
        # Minimal 1 sampel ke train, sisanya dibagi val/test
        train_parts, val_parts, test_parts = [], [], []
        for key in small_keys:
            subset = df_small[df_small[stratify_col] == key].sample(
                frac=1, random_state=seed
            )
            n = len(subset)
            n_train = max(1, round(n * 0.70))
            n_val   = max(0, round((n - n_train) * 0.50))
            train_parts.append(subset.iloc[:n_train])
            val_parts.append(subset.iloc[n_train:n_train + n_val])
            test_parts.append(subset.iloc[n_train + n_val:])

        train_s = pd.concat(train_parts) if train_parts else pd.DataFrame()
        val_s   = pd.concat(val_parts)   if val_parts   else pd.DataFrame()
        test_s  = pd.concat(test_parts)  if test_parts  else pd.DataFrame()

        train = pd.concat([train_n, train_s]).sample(frac=1, random_state=seed)
        val   = pd.concat([val_n,   val_s  ]).sample(frac=1, random_state=seed)
        test  = pd.concat([test_n,  test_s ]).sample(frac=1, random_state=seed)
    else:
        train, val, test = train_n, val_n, test_n

    return train, val, test


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE EKSEKUSI — hanya berjalan saat: python scripts/preprocessing.py
# Meng-import modul ini TIDAK menjalankan apa pun di bawah ini.
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # -- Stemmer banner (rule-based, Sastrawi dinonaktifkan) --
    print("Stemming dinonaktifkan — normalisasi slang digunakan sebagai pengganti")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load Data ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("PREPROCESSING PIPELINE — ABSA Indonesia")
    print(f"{'='*60}")
    print(f"\nLoading: {INPUT_FILE}")

    df = pd.read_excel(INPUT_FILE)
    print(f"Total baris loaded: {len(df)}")
    print(f"Kolom: {list(df.columns)}")

    # ── Identifikasi Kolom Aspek ──────────────────────────────────────────────
    # Cari kolom sentimen per aspek di dataframe
    # Bisa berformat: 'kualitas_produk', 'sentimen_kualitas_produk', dll.

    aspect_col_map = {}
    for asp in ASPECTS:
        candidates = [c for c in df.columns if asp in c.lower()]
        if candidates:
            # Pilih kolom yang paling spesifik (terpendek)
            aspect_col_map[asp] = min(candidates, key=len)
        else:
            print(f"⚠️  Kolom untuk aspek '{asp}' tidak ditemukan!")

    print(f"\nMapping kolom aspek:")
    for asp, col in aspect_col_map.items():
        print(f"  {asp} → '{col}'")

    # Identifikasi kolom teks review
    review_col_candidates = [c for c in df.columns if any(
        kw in c.lower() for kw in ["review", "text", "ulasan", "komentar", "content"]
    )]
    if review_col_candidates:
        review_col = review_col_candidates[0]
    else:
        review_col = df.columns[0]  # fallback
    print(f"\nKolom review: '{review_col}'")

    # Identifikasi kolom implicit flag (opsional)
    implicit_col_map = {}
    for asp in ASPECTS:
        candidates = [c for c in df.columns if "implicit" in c.lower() and asp in c.lower()]
        if candidates:
            implicit_col_map[asp] = candidates[0]

    # ── Cleaning ──────────────────────────────────────────────────────────────

    print(f"\n{'─'*40}")
    print("Cleaning teks review...")

    df["review_clean"] = df[review_col].apply(clean_text)

    # Hitung statistik cleaning
    empty_after = (df["review_clean"] == "").sum()
    print(f"Review kosong setelah cleaning: {empty_after}")
    if empty_after > 0:
        df = df[df["review_clean"] != ""].reset_index(drop=True)
        print(f"→ Dihapus. Sisa: {len(df)} baris")

    # Contoh hasil cleaning
    print("\nContoh hasil cleaning (5 baris):")
    sample_cols = [review_col, "review_clean"]
    print(df[sample_cols].head(5).to_string())

    # ── Statistik Distribusi Label ────────────────────────────────────────────

    print(f"\n{'─'*40}")
    print("Distribusi label per aspek:")
    print(f"{'─'*40}")

    label_stats = {}
    for asp, col in aspect_col_map.items():
        counts = df[col].value_counts(dropna=False)
        total_labeled = counts[counts.index.notna()].sum()
        not_mentioned = counts[counts.index.isna()].sum() if counts.index.isna().any() else 0
        label_stats[asp] = {
            "total": len(df),
            "labeled": int(total_labeled),
            "not_mentioned": int(not_mentioned),
            "distribution": counts.to_dict(),
        }
        print(f"\n  {asp} (n={total_labeled}):")
        for label, cnt in counts.items():
            tag = "(NaN)" if pd.isna(label) else label
            print(f"    {tag}: {cnt}")

    # Simpan statistik
    stats_path = OUTPUT_DIR / "label_statistics.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        # Convert keys untuk JSON serialization
        serializable = {}
        for asp, stat in label_stats.items():
            serializable[asp] = {
                "total": stat["total"],
                "labeled": stat["labeled"],
                "not_mentioned": stat["not_mentioned"],
            }
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"\nStatistik disimpan: {stats_path}")

    # ── Format 1: Flat (untuk SVM / Logistic Regression) ─────────────────────
    # Setiap baris = satu (review, aspek, sentimen)
    # Aspek NaN di-skip

    print(f"\n{'─'*40}")
    print("Membuat format FLAT (SVM/LR)...")

    flat_rows = []
    for _, row in df.iterrows():
        for asp, col in aspect_col_map.items():
            sentiment = row[col]
            if pd.isna(sentiment):
                continue  # skip aspek tidak disebut
            sentiment_str = str(sentiment).lower().strip()
            if sentiment_str not in SENTIMENT_MAP:
                continue  # skip label tidak dikenal

            flat_row = {
                "review_original": row[review_col],
                "review_clean":    row["review_clean"],
                "aspect":          asp,
                "sentiment":       sentiment_str,
                "sentiment_label": SENTIMENT_MAP[sentiment_str],
            }

            # Tambah implicit flag kalau ada
            if asp in implicit_col_map:
                flat_row["is_implicit"] = row[implicit_col_map[asp]]

            flat_rows.append(flat_row)

    df_flat = pd.DataFrame(flat_rows)
    print(f"Total sampel flat: {len(df_flat)}")
    print(f"\nDistribusi per aspek:")
    print(df_flat.groupby(["aspect", "sentiment"]).size().unstack(fill_value=0))

    flat_path = OUTPUT_DIR / "dataset_flat.csv"
    df_flat.to_csv(flat_path, index=False, encoding="utf-8-sig")
    print(f"\nDisimpan: {flat_path}")

    # ── Format 2: Sentence-Pair (untuk IndoBERT / IndoBERTweet) ──────────────
    # Setiap baris = (review + auxiliary_sentence, aspek, sentimen)
    # Auxiliary sentence: "Bagaimana {aspek} produk ini?"

    print(f"\n{'─'*40}")
    print("Membuat format SENTENCE-PAIR (IndoBERT/IndoBERTweet)...")

    pair_rows = []
    for _, row in df.iterrows():
        for asp, col in aspect_col_map.items():
            sentiment = row[col]
            if pd.isna(sentiment):
                continue
            sentiment_str = str(sentiment).lower().strip()
            if sentiment_str not in SENTIMENT_MAP:
                continue

            aux = AUXILIARY_SENTENCES.get(asp, f"Bagaimana {asp} produk ini?")

            pair_row = {
                "sentence_a":      row["review_clean"],   # review (sudah clean)
                "sentence_b":      aux,                    # auxiliary question
                "text_pair":       f"{row['review_clean']} [SEP] {aux}",
                "aspect":          asp,
                "sentiment":       sentiment_str,
                "sentiment_label": SENTIMENT_MAP[sentiment_str],
                "review_original": row[review_col],
            }

            if asp in implicit_col_map:
                pair_row["is_implicit"] = row[implicit_col_map[asp]]

            pair_rows.append(pair_row)

    df_pair = pd.DataFrame(pair_rows)
    print(f"Total sampel sentence-pair: {len(df_pair)}")

    pair_path = OUTPUT_DIR / "dataset_sentence_pair.csv"
    df_pair.to_csv(pair_path, index=False, encoding="utf-8-sig")
    print(f"Disimpan: {pair_path}")

    # ── Train/Val/Test Split (70/15/15 stratified) ────────────────────────────

    print(f"\n{'─'*40}")
    print("Membuat train/val/test split (70/15/15, stratified)...")

    # Buat kolom stratifikasi: aspek + sentimen
    df_flat["strat_key"]  = df_flat["aspect"] + "_" + df_flat["sentiment"]
    df_pair["strat_key"]  = df_pair["aspect"] + "_" + df_pair["sentiment"]

    # Split flat
    train_flat, val_flat, test_flat = stratified_split(df_flat, "strat_key")
    print(f"\nFlat  — Train: {len(train_flat)}, Val: {len(val_flat)}, Test: {len(test_flat)}")

    # Split pair (gunakan indeks yang sama agar konsisten)
    # Pair dibuat dari review yang sama, jadi kita harus match via review_original
    # Cara paling aman: split berdasarkan unique review_original
    unique_reviews = df["review_clean"].astype(str).unique().tolist()
    train_rev, temp_rev = train_test_split(unique_reviews, test_size=0.30, random_state=42)
    val_rev, test_rev   = train_test_split(temp_rev, test_size=0.50, random_state=42)

    train_pair = df_pair[df_pair["sentence_a"].isin(train_rev)]
    val_pair   = df_pair[df_pair["sentence_a"].isin(val_rev)]
    test_pair  = df_pair[df_pair["sentence_a"].isin(test_rev)]
    print(f"Pair  — Train: {len(train_pair)}, Val: {len(val_pair)}, Test: {len(test_pair)}")

    # Simpan split
    splits_dir = OUTPUT_DIR / "splits"
    splits_dir.mkdir(exist_ok=True)

    for name, split_df in [
        ("train_flat", train_flat), ("val_flat", val_flat), ("test_flat", test_flat),
        ("train_pair", train_pair), ("val_pair", val_pair), ("test_pair", test_pair),
    ]:
        path = splits_dir / f"{name}.csv"
        split_df.drop(columns=["strat_key"], errors="ignore").to_csv(
            path, index=False, encoding="utf-8-sig"
        )
        print(f"  Saved: {path}")

    # ── Summary ───────────────────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("PREPROCESSING SELESAI")
    print(f"{'='*60}")
    print(f"""
Output files:
  data/processed/
  ├── dataset_flat.csv          ← untuk SVM & Logistic Regression
  ├── dataset_sentence_pair.csv ← untuk IndoBERT & IndoBERTweet
  ├── label_statistics.json     ← distribusi label
  └── splits/
      ├── train_flat.csv  ({len(train_flat)} baris)
      ├── val_flat.csv    ({len(val_flat)} baris)
      ├── test_flat.csv   ({len(test_flat)} baris)
      ├── train_pair.csv  ({len(train_pair)} baris)
      ├── val_pair.csv    ({len(val_pair)} baris)
      └── test_pair.csv   ({len(test_pair)} baris)

Catatan Limitasi (untuk laporan):
  - Aspek 'harga' underrepresented (~85 sampel)
  - Evaluasi menggunakan per-class F1 di samping macro F1
  - Perbandingan SVM vs IndoBERT tidak apple-to-apple karena
    format input berbeda (single-sentence vs sentence-pair)
    → dokumentasikan sebagai confounding variable
""")
