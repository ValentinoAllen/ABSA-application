"""
Model 1 (controlled) — TF-IDF + SVM (RBF), UNIFIED sentence-pair, 4 kelas ACD+ASC.
Wrapper tipis di atas engine train_tfidf_sentpair.py (versi rekonstruksi tidak_disebut).

Output: models/svm_sp/, results/svm_sp/  (TIDAK menimpa svm_v2/svm_acd)
Jalankan dari root proyek: python scripts/train_svm_sentpair.py
Untuk hasil FINAL laporan: ubah quick=False (grid penuh; SVM RBF pada ~6,3k sampel lebih lama).
"""
from train_tfidf_sentpair import main

if __name__ == "__main__":
    main(model="svm", tag="svm_sp", quick=False)