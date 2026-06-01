"""
Fase 1 — Data Collection & Preparation (v3)
ABSA Shopee Indonesia · COMP6885001

Kategori produk: elektronik / fashion / rumah_tangga
"""

import os
import subprocess
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
ANNOTATED_DIR = Path("data/annotated")

TARGET_TOTAL = 4500
TARGET_PER_RATING = TARGET_TOTAL // 5
ANNOTATE_SAMPLE = 1500

ASPECT_COLUMNS = [
    "kualitas_produk",
    "harga",
    "pengiriman",
    "layanan_penjual",
    "kemasan",
]

PRODUCT_CATEGORIES = ["elektronik", "fashion", "rumah_tangga"]

# Keyword mapping untuk auto-detect kategori dari nama kolom/nilai di dataset
CATEGORY_KEYWORDS = {
    "elektronik": [
        "elektronik", "electronic", "gadget", "hp", "handphone", "laptop",
        "komputer", "phone", "smartphone", "tablet", "kamera", "camera",
        "headset", "earphone", "charger", "powerbank", "printer", "tv",
        "televisi", "audio", "speaker",
    ],
    "fashion": [
        "fashion", "pakaian", "baju", "kaos", "kemeja", "celana", "rok",
        "dress", "jaket", "sepatu", "sandal", "tas", "dompet", "aksesoris",
        "jam tangan", "ikat pinggang", "topi", "hijab", "kerudung",
        "clothing", "apparel", "shirt", "pants", "shoes", "bag",
    ],
    "rumah_tangga": [
        "rumah tangga", "dapur", "perabot", "furniture", "kasur", "bantal",
        "sprei", "handuk", "peralatan makan", "perlengkapan mandi",
        "dekorasi", "lampu", "kipas", "rice cooker", "blender", "wajan",
        "panci", "gelas", "piring", "home", "household", "kitchen",
        "alat masak", "pembersih", "deterjen",
    ],
}

DATASETS = [
    {
        "name": "tokopedia-product-reviews",
        "slug": "farhan999/tokopedia-product-reviews",
    },
    {
        "name": "tokopedia-shopee-review",
        "slug": "silviamargareta/dataset-review",
    },
    {
        "name": "tokopedia-product-reviews-2025",
        "slug": "salmanabdu/tokopedia-product-reviews-2025",
    },
]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def run_kaggle(args):
    try:
        result = subprocess.run(
            ["kaggle"] + args,
            capture_output=True, text=True, env=os.environ.copy(),
        )
        return result.returncode == 0, result.stderr.strip()
    except FileNotFoundError:
        return False, "kaggle not found"


def detect_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    str_cols = df.select_dtypes(include="object").columns.tolist()
    if str_cols:
        avg = {c: df[c].dropna().astype(str).str.len().mean() for c in str_cols}
        return max(avg, key=avg.get)
    return None


def load_csv_safe(path):
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep, on_bad_lines="skip", low_memory=False)
            if len(df.columns) > 1:
                return df
        except Exception:
            continue
    return None


def infer_category_from_text(text):
    """Infer category dari teks (nama produk atau kategori kolom)."""
    text_lower = str(text).lower()
    for cat, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return cat
    return None


def assign_categories(df):
    """
    Coba detect kategori dari:
    1. Kolom category/kategori jika ada
    2. Kolom product name jika ada
    3. Fallback: distribusi merata ke 3 kategori
    """
    # Cari kolom kategori
    cat_col = None
    for c in ["category", "kategori", "product_category", "type", "tipe", "Category"]:
        if c in df.columns:
            cat_col = c
            break

    # Cari kolom nama produk
    name_col = None
    for c in ["product_name", "nama_produk", "name", "product", "item", "Product Name"]:
        if c in df.columns:
            name_col = c
            break

    categories = []
    for i, row in df.iterrows():
        cat = None

        # Coba dari kolom kategori
        if cat_col:
            cat = infer_category_from_text(row[cat_col])

        # Coba dari nama produk
        if cat is None and name_col:
            cat = infer_category_from_text(row[name_col])

        # Fallback: distribusi merata
        if cat is None:
            cat = PRODUCT_CATEGORIES[i % 3]

        categories.append(cat)

    return categories


# ─────────────────────────────────────────────
# STEP 1 — SETUP
# ─────────────────────────────────────────────
print("\n" + "═" * 58)
print("  ABSA Shopee · Fase 1 — Data Collection v3")
print("  Kategori: Elektronik · Fashion · Rumah Tangga")
print("═" * 58)

for d in [RAW_DIR, PROCESSED_DIR, ANNOTATED_DIR]:
    d.mkdir(parents=True, exist_ok=True)
print("✅ Folders ready\n")


# ─────────────────────────────────────────────
# STEP 2 — KAGGLE DOWNLOAD
# ─────────────────────────────────────────────
print("📥 Downloading from Kaggle...")
downloaded = []
for ds in DATASETS:
    dest = RAW_DIR / ds["name"]
    dest.mkdir(exist_ok=True)
    print(f"  → {ds['slug']}")
    ok, err = run_kaggle(["datasets", "download", "-d", ds["slug"], "-p", str(dest), "--unzip"])
    if ok:
        files = list(dest.glob("**/*.csv"))
        print(f"     ✅ {len(files)} file(s)")
        downloaded.extend(files)
    else:
        print(f"     ⚠️  Skipped: {err or 'unknown'}")

print(f"\n✅ CSV files found: {len(downloaded)}\n")


# ─────────────────────────────────────────────
# STEP 3 — HUGGINGFACE FALLBACK
# ─────────────────────────────────────────────
hf_frames = []
print("🤗 HuggingFace fallback datasets...")
try:
    from datasets import load_dataset

    try:
        print("  → sekarmulyani/ulasan-beauty-products (→ fashion)...")
        ds = load_dataset("sekarmulyani/ulasan-beauty-products")
        for split in ds:
            df_hf = ds[split].to_pandas()
            for c in ["ulasan", "review", "text", "content"]:
                if c in df_hf.columns:
                    df_hf = df_hf.rename(columns={c: "review"})
                    break
            for c in ["rating", "score", "bintang"]:
                if c in df_hf.columns:
                    df_hf = df_hf.rename(columns={c: "rating"})
                    break
            df_hf["product_category"] = "fashion"
            hf_frames.append(df_hf)
            print(f"     ✅ {split}: {len(df_hf)} rows")
    except Exception as e:
        print(f"     ⚠️  {e}")

except ImportError:
    print("  ⚠️  datasets not installed")

print()


# ─────────────────────────────────────────────
# STEP 4 — COMBINE
# ─────────────────────────────────────────────
print("🔗 Combining sources...")
all_frames = []

for csv_path in downloaded:
    df = load_csv_safe(csv_path)
    if df is None:
        print(f"  ⚠️  Cannot parse: {csv_path.name}")
        continue

    review_col = detect_col(df, ["review", "ulasan", "text", "content", "komentar",
                                  "Review", "review_text", "Customer Review"])
    if review_col is None:
        print(f"  ⚠️  No review col: {csv_path.name}")
        continue

    rating_col = None
    for c in ["rating", "bintang", "score", "stars", "Rating",
              "Customer Rating", "Overall Rating"]:
        if c in df.columns:
            rating_col = c
            break

    norm = pd.DataFrame()
    norm["review"] = df[review_col].astype(str)
    norm["rating"] = pd.to_numeric(df[rating_col], errors="coerce") if rating_col else np.nan
    norm["source"] = csv_path.parent.name
    norm["product_category"] = assign_categories(df)

    all_frames.append(norm)
    cat_dist = norm["product_category"].value_counts().to_dict()
    print(f"  ✅ {csv_path.name}: {len(norm)} rows | {cat_dist}")

for df_hf in hf_frames:
    review_col = detect_col(df_hf, ["review", "ulasan", "text", "content"])
    if review_col is None:
        continue
    rating_col = next((c for c in ["rating", "score", "bintang"] if c in df_hf.columns), None)
    norm = pd.DataFrame()
    norm["review"] = df_hf[review_col].astype(str)
    norm["rating"] = pd.to_numeric(df_hf[rating_col], errors="coerce") if rating_col else np.nan
    norm["source"] = "huggingface"
    norm["product_category"] = df_hf.get("product_category", pd.Series(["fashion"] * len(df_hf)))
    all_frames.append(norm)

if not all_frames:
    print("\n❌ Tidak ada data berhasil dimuat.")
    sys.exit(1)

combined = pd.concat(all_frames, ignore_index=True)
print(f"\n  Raw combined: {len(combined):,} rows")


# ─────────────────────────────────────────────
# STEP 5 — CLEAN
# ─────────────────────────────────────────────
print("\n🧹 Cleaning...")
combined = combined[combined["review"].str.len() > 10]
before = len(combined)
combined = combined.drop_duplicates(subset=["review"])
print(f"  Removed {before - len(combined):,} duplicates")
combined["rating"] = pd.to_numeric(combined["rating"], errors="coerce")
combined["rating"] = combined["rating"].clip(1, 5).round().astype("Int64")
print(f"  Clean total: {len(combined):,}")
print(f"\n  Rating distribution:\n{combined['rating'].value_counts().sort_index().to_string()}")
print(f"\n  Category distribution:\n{combined['product_category'].value_counts().to_string()}")


# ─────────────────────────────────────────────
# STEP 6 — BALANCED SAMPLE (4500)
# Balanced by BOTH rating AND category
# ─────────────────────────────────────────────
print(f"\n⚖️  Balanced sample ({TARGET_TOTAL} rows)...")

# Target: 1500 per category, 300 per rating within each category
TARGET_PER_CAT = TARGET_TOTAL // 3       # 1500
TARGET_PER_RATING_PER_CAT = TARGET_PER_CAT // 5  # 300

sampled_frames = []
for cat in PRODUCT_CATEGORIES:
    cat_pool = combined[combined["product_category"] == cat]
    cat_frames = []
    for r in range(1, 6):
        pool = cat_pool[cat_pool["rating"] == r]
        n = min(TARGET_PER_RATING_PER_CAT, len(pool))
        if n > 0:
            cat_frames.append(pool.sample(n=n, random_state=42))
    if cat_frames:
        cat_df = pd.concat(cat_frames)
        # Fill up to 1500 from unrated if needed
        if len(cat_df) < TARGET_PER_CAT:
            unrated = cat_pool[cat_pool["rating"].isna()]
            need = TARGET_PER_CAT - len(cat_df)
            if len(unrated) > 0:
                extra = unrated.sample(n=min(need, len(unrated)), random_state=42)
                cat_df = pd.concat([cat_df, extra])
        sampled_frames.append(cat_df)
        print(f"  {cat}: {len(cat_df)} rows")
    else:
        print(f"  ⚠️  {cat}: no data found, will use fallback distribution")

if not sampled_frames:
    # Fallback: just sample from combined without category balance
    print("  ⚠️  Category-balanced sampling failed, using simple balanced sample...")
    for r in range(1, 6):
        pool = combined[combined["rating"] == r]
        n = min(TARGET_PER_RATING, len(pool))
        if n > 0:
            sampled_frames.append(pool.sample(n=n, random_state=42))

full_dataset = pd.concat(sampled_frames, ignore_index=True)
full_dataset = full_dataset.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"\n  ✅ Final dataset: {len(full_dataset):,} rows")
print(f"  Category dist: {full_dataset['product_category'].value_counts().to_dict()}")

full_path = PROCESSED_DIR / "full_dataset.csv"
full_dataset.to_csv(full_path, index=False)
print(f"💾 Saved: {full_path}")


# ─────────────────────────────────────────────
# STEP 7 — ANNOTATION FILE (1500 rows)
# 500 per category, 100 per rating per category
# ─────────────────────────────────────────────
print(f"\n📝 Annotation file ({ANNOTATE_SAMPLE} rows)...")

ANNOTATE_PER_CAT = ANNOTATE_SAMPLE // 3      # 500
ANNOTATE_PER_RATING = ANNOTATE_PER_CAT // 5  # 100

annotate_frames = []
for cat in PRODUCT_CATEGORIES:
    cat_pool = full_dataset[full_dataset["product_category"] == cat]
    for r in range(1, 6):
        pool = cat_pool[cat_pool["rating"] == r]
        n = min(ANNOTATE_PER_RATING, len(pool))
        if n > 0:
            annotate_frames.append(pool.sample(n=n, random_state=99))

to_annotate = pd.concat(annotate_frames, ignore_index=True)
to_annotate = to_annotate.sample(frac=1, random_state=99).reset_index(drop=True)

# ── Sentiment columns ─────────────────
for col in ASPECT_COLUMNS:
    to_annotate[col] = "none"

# ── Implicit flag columns ─────────────
for col in ASPECT_COLUMNS:
    to_annotate[f"{col}_implicit"] = False

# ── Metadata ──────────────────────────
to_annotate["annotated"] = False
to_annotate["annotated_at"] = ""
to_annotate["notes"] = ""

annotate_path = ANNOTATED_DIR / "to_annotate.xlsx"
to_annotate.to_excel(annotate_path, index=False)

print(f"💾 Saved: {annotate_path}")
print(f"   Rows: {len(to_annotate)}")
print(f"   Category dist: {to_annotate['product_category'].value_counts().to_dict()}")
print(f"   Columns ({len(to_annotate.columns)}): {list(to_annotate.columns)}")


# ─────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────
print("\n" + "═" * 58)
print("  ✅ Fase 1 selesai!")
print("═" * 58)
print(f"""
  Output:
    data/processed/full_dataset.csv   ({len(full_dataset):,} rows)
    data/annotated/to_annotate.xlsx   ({len(to_annotate):,} rows)

  Distribusi anotasi target:
    Elektronik  : ~500 ulasan (100 per bintang)
    Fashion     : ~500 ulasan (100 per bintang)
    Rumah Tangga: ~500 ulasan (100 per bintang)

  Kolom anotasi per aspek:
    [aspek]          → none / positive / negative / neutral
    [aspek]_implicit → True (implisit) / False (eksplisit)

  Langkah berikutnya:
    streamlit run annotation_tool.py
""")