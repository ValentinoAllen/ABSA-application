# Aplikasi ABSA — Ulasan E-Commerce Indonesia

Aplikasi web (Streamlit + Plotly) untuk Aspect-Based Sentiment Analysis pada
ulasan produk e-commerce Indonesia. Satu ulasan dianalisis pada lima aspek
sekaligus: **Kualitas Produk, Harga, Pengiriman, Layanan Penjual, Kemasan**.

Model utama: **IndoBERT** (arsitektur *unified* sentence-pair — satu model untuk
semua aspek). Tersedia juga IndoBERTweet, TF-IDF+SVM, dan TF-IDF+LR untuk
keperluan demo perbandingan.

## Struktur

```
absa_app/
├── app/
│   ├── streamlit_app.py      # UI + visualisasi
│   ├── inference.py          # mesin inferensi (BERT unified + TF-IDF per-aspek)
│   ├── text_preprocessing.py # pipeline preprocessing
│   └── config.py             # aspek, auxiliary sentence, label, path model
├── requirements.txt
└── README.md
```

## Cara menjalankan

1. Salin folder `absa_app/` ke **root proyek** (folder yang berisi `models/`),
   atau jalankan dari root proyek dengan path lengkap ke `streamlit_app.py`.

2. Pasang dependensi (idealnya di virtualenv proyek `.venv`):

   ```bash
   pip install -r absa_app/requirements.txt
   ```

3. Jalankan **dari root proyek** supaya path `models/...` resolve:

   ```bash
   streamlit run absa_app/app/streamlit_app.py
   ```

   Jika strukturnya berbeda, set root secara eksplisit:

   ```bash
   export ABSA_PROJECT_ROOT=/path/ke/proyek
   streamlit run absa_app/app/streamlit_app.py
   ```

## ✅ Checklist integrasi (verifikasi 4 hal ini)

Kode ini dibangun dari struktur proyek yang sudah ada, tetapi karena model
hasil training ada di mesin Anda, **konfirmasikan 4 titik berikut** sebelum demo:

1. **Path & isi folder model** — `config.py → MODEL_REGISTRY`.
   - BERT: `models/indobert/` dan `models/indobertweet/` harus berisi checkpoint
     HuggingFace (`config.json`, `tokenizer.*`, dan bobot model). Jika Anda
     menyimpan ke subfolder (mis. `checkpoint-best/`), arahkan `path` ke sana.
   - TF-IDF: pola nama file `{aspect}_svm.pkl` / `{aspect}_lr.pkl`. Sesuaikan
     `pattern` bila berbeda.

2. **Urutan label sentimen** — `config.py → SENTIMENT_FALLBACK_ID2LABEL`.
   App mengutamakan `model.config.id2label` dari checkpoint. Jika checkpoint
   menyimpan label generik (`LABEL_0`…), app memakai fallback `{0:negatif,
   1:netral, 2:positif}` dan menampilkan peringatan. **Cocokkan urutan ini
   dengan label saat training** (counts train tercatat `[677, 32, 650]` untuk
   index `[0, 1, 2]`).

3. **Parity preprocessing** — `text_preprocessing.py`.
   App otomatis mencoba mengimpor `scripts/preprocessing.py` (fungsi
   `preprocess_text`). Jika nama fungsi berbeda, ubah baris impornya. Bila impor
   gagal, dipakai fallback bawaan yang meniru pipeline laporan — untuk akurasi
   maksimal, pastikan preprocessing inferensi identik dengan training.

4. **Format serialisasi TF-IDF** (hanya jika ingin pakai SVM/LR) —
   `inference.py → TfidfAbsaPredictor._unpack()`. Mendukung sklearn `Pipeline`
   atau dict `{'vectorizer','model'}`. Sesuaikan jika format `.pkl` Anda lain.

## Catatan metodologis

- Aspek **binary** (Pengiriman, Layanan Penjual, Kemasan) ditampilkan tanpa
  kelas netral, mengikuti Strategi Evaluasi Adaptif (Opsi B). Probabilitas
  netral tetap dihitung model tapi diabaikan saat memilih label akhir.
- Model memprediksi **sentimen untuk setiap kategori aspek**; ia tidak dilatih
  mendeteksi apakah suatu aspek benar-benar disebutkan. Toggle "tandai aspek
  berkeyakinan rendah" di sidebar hanyalah heuristik tampilan, bukan output ACD
  terlatih.
- Waktu inferensi ditampilkan di UI (target < 5 detik). Model dimuat sekali
  via cache; latensi yang relevan adalah inferensi setelah model termuat.
