"""
Model 2 (controlled) — TF-IDF + Logistic Regression (L2), UNIFIED sentence-pair,
4 kelas ACD+ASC. Wrapper tipis di atas engine train_tfidf_sentpair.py.

Output: models/lr_sp/, results/lr_sp/  (TIDAK menimpa models/lr atau lr_acd)
Jalankan dari root proyek: python scripts/train_lr_sentpair.py
Untuk hasil FINAL laporan: ubah quick=False (LR relatif cepat).
"""
from train_tfidf_sentpair import main

if __name__ == "__main__":
    main(model="lr", tag="lr_sp", quick=False)