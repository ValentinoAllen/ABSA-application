"""
Konfigurasi aplikasi ABSA.

Semua konstanta domain (aspek, auxiliary sentence, label sentimen, lokasi model)
dikumpulkan di sini supaya mudah disesuaikan tanpa menyentuh logika inferensi/UI.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Lokasi root proyek.
# Default = current working directory. Jalankan `streamlit run` dari ROOT proyek
# (folder yang berisi `models/`) supaya path relatif di bawah ini resolve.
# Override kalau perlu:  export ABSA_PROJECT_ROOT=/path/ke/proyek
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("ABSA_PROJECT_ROOT", Path.cwd())).resolve()

# ---------------------------------------------------------------------------
# Aspek & auxiliary sentence (urutan ini dipakai konsisten di seluruh app)
# ---------------------------------------------------------------------------
ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]

ASPECT_DISPLAY = {
    "kualitas_produk": "Kualitas Produk",
    "harga": "Harga",
    "pengiriman": "Pengiriman",
    "layanan_penjual": "Layanan Penjual",
    "kemasan": "Kemasan",
}

ASPECT_ICON = {
    "kualitas_produk": "📦",
    "harga": "💰",
    "pengiriman": "🚚",
    "layanan_penjual": "🧑‍💼",
    "kemasan": "🎁",
}

# Auxiliary sentence (Sentence B) — HARUS sama persis dengan yang dipakai saat training.
AUX_SENTENCES = {
    "kualitas_produk": "Bagaimana kualitas produk ini?",
    "harga": "Bagaimana harga produk ini?",
    "pengiriman": "Bagaimana pengiriman produk ini?",
    "layanan_penjual": "Bagaimana layanan penjual produk ini?",
    "kemasan": "Bagaimana kemasan produk ini?",
}

# Tipe task per aspek (Strategi Evaluasi Adaptif / Opsi B).
# Aspek "binary" → kelas netral diabaikan saat menentukan prediksi akhir,
# selaras dengan cara model dievaluasi di laporan.
TASK_TYPE = {
    "kualitas_produk": "ternary",
    "harga": "ternary",
    "pengiriman": "binary",
    "layanan_penjual": "binary",
    "kemasan": "binary",
}

# ---------------------------------------------------------------------------
# Label sentimen
# ---------------------------------------------------------------------------
# App akan PRIORITASKAN model.config.id2label dari checkpoint.
# Fallback ini hanya dipakai jika config menyimpan label generik ("LABEL_0", ...).
# Model ACD 4-kelas: index [0,1,2,3] = [negatif, netral, positif, tidak_disebut].
SENTIMENT_FALLBACK_ID2LABEL = {0: "negatif", 1: "netral", 2: "positif", 3: "tidak_disebut"}

SENTIMENT_COLORS = {
    "positif": "#16a34a",   # hijau
    "netral": "#94a3b8",    # abu
    "negatif": "#dc2626",   # merah
    "tidak_disebut": "#cbd5e1",     # abu terang — aspek tidak disebut (ACD)
    "tidak_disebutkan": "#cbd5e1",  # alias lama (heuristik threshold low-confidence)
}

SENTIMENT_DISPLAY = {
    "positif": "Positif",
    "netral": "Netral",
    "negatif": "Negatif",
    "tidak_disebut": "Tidak disebut",   # hasil ACD: aspek tidak disebut di ulasan
    "tidak_disebutkan": "Tidak yakin",  # alias lama (heuristik threshold)
}

# ---------------------------------------------------------------------------
# Registry model.
# - type "bert"  → checkpoint HuggingFace (unified, 1 model semua aspek)
# - type "tfidf" → 1 file .pkl per aspek (best-effort; lihat catatan di inference.py)
# ---------------------------------------------------------------------------
# Diarahkan ke model ACD 4-kelas (_acd). Model lama tetap di disk (untuk laporan)
# tetapi tidak lagi dipakai app — app kini melakukan ACD (deteksi aspek) + ASC.
MODEL_REGISTRY = {
    "IndoBERT (rekomendasi)": {
        "type": "bert",
        "path": PROJECT_ROOT / "models" / "indobert_acd",
    },
    "IndoBERTweet": {
        "type": "bert",
        "path": PROJECT_ROOT / "models" / "indobertweet_acd",
    },
    "TF-IDF + SVM": {
        "type": "tfidf",
        "dir": PROJECT_ROOT / "models" / "svm_acd",
        "pattern": "{aspect}_svm.pkl",
    },
    "TF-IDF + LR": {
        "type": "tfidf",
        "dir": PROJECT_ROOT / "models" / "lr_acd",
        "pattern": "{aspect}_lr.pkl",
    },
}

DEFAULT_MODEL = "IndoBERT (rekomendasi)"

# Panjang token maksimum (sama dengan training Model 3/4).
MAX_SEQ_LENGTH = 128

# Lokasi kamus slang opsional (JSON {"slang": "baku"}). Kalau tidak ada, pakai built-in.
SLANG_DICT_PATH = PROJECT_ROOT / "data" / "slang_dict.json"

# Contoh ulasan untuk tombol demo.
EXAMPLE_REVIEWS = [
    "pengiriman sangat lama hampir seminggu tapi harganya murah dan barangnya berkualitas bagus",
    "respon penjual cepat dan ramah, packing aman berlapis bubble wrap",
    "barang tidak sesuai gambar, kualitas mengecewakan dan kurirnya tidak ramah",
    "produk original sesuai deskripsi, harga worth it, pengiriman cepat sampai",
    "kemasan rusak parah waktu sampai, tapi seller fast respon dan langsung ganti",
]
