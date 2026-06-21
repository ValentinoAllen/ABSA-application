"""
Model 1 (ACD) — TF-IDF + SVM (RBF), 4 kelas per-aspek termasuk `tidak_disebut`.
Wrapper tipis di atas engine train_tfidf_acd.py. class_weight='balanced' (no SMOTE).
Output: models/svm_acd/{aspect}_svm.pkl, results/svm_acd/  (TIDAK menimpa models/svm_v2).

Jalankan: python scripts/train_svm_v2_acd.py
"""
from train_tfidf_acd import main

if __name__ == "__main__":
    main(model="svm", tag="svm", suffix="svm")
