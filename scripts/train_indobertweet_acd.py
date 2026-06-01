"""
Model 4 — IndoBERTweet Fine-tuned ACD+ASC (4 kelas).
Wrapper tipis di atas engine train_indobert_acd.py (logika identik, beda base model + dir).
Output: models/indobertweet_acd/, results/indobertweet_acd/  (TIDAK menimpa models/indobertweet).

Jalankan:  python scripts/train_indobertweet_acd.py
"""
from train_indobert_acd import main

if __name__ == "__main__":
    main(base_model="indolem/indobertweet-base-uncased", tag="indobertweet")
