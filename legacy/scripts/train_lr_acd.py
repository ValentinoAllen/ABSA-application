"""
Model 2 (ACD) — TF-IDF + Logistic Regression (L2), 4 kelas per-aspek termasuk `tidak_disebut`.
Wrapper tipis di atas engine train_tfidf_acd.py. class_weight='balanced' (no SMOTE, no pseudo-label).
Output: models/lr_acd/{aspect}_lr.pkl, results/lr_acd/  (TIDAK menimpa models/lr).

Jalankan: python scripts/train_lr_acd.py
"""
from train_tfidf_acd import main

if __name__ == "__main__":
    main(model="lr", tag="lr", suffix="lr")
