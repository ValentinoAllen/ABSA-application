"""
Model 4 — IndoBERTweet Fine-tuned (Unified Sentence-Pair, Opsi B)
COMP6885001 — Natural Language Processing
Aspect-Based Sentiment Analysis untuk Ulasan Produk E-Commerce Indonesia

================================================================================
DESAIN EKSPERIMEN
================================================================================

Berbeda dengan Model 1 (SVM) dan Model 2 (LR) yang per-aspek, Model 3 menggunakan
arsitektur unified sentence-pair (Sun et al. 2019, Yulianti & Nissa 2022):
  - SATU model klasifikasi dilatih pada semua (ulasan, aspek)-pair.
  - Setiap baris training: Sentence A = review, Sentence B = auxiliary sentence
    (mis. "Bagaimana kualitas produk ini?").
  - Cross-attention BERT memanfaatkan relasi implisit antara review dan aspek.

Pemilihan format ini mengikuti best-practice literatur per kategori arsitektur:
  - Model leksikal (SVM, LR) → per-aspek, single-sentence (Wulandari 2021).
  - Model kontekstual (BERT)  → unified, sentence-pair (Sun et al. 2019).
Perbedaan format ini adalah CONFOUNDING VARIABLE yang didokumentasikan di
Subbab 3.3.2 laporan dan dibahas di Bab 4.7 Pembahasan.

================================================================================
STRATEGI EVALUASI ADAPTIF (Opsi B, Subbab 3.5)
================================================================================
Konsisten dengan Model 2 (LR):
  - Kualitas Produk, Harga    → TERNARY (positif, netral, negatif)
  - Pengiriman, Layanan Penjual, Kemasan → BINARY (positif, negatif)
    Sampel netral di-drop pada ketiga aspek tersebut.

Implementasi: kelas netral pada BINARY_ASPECTS dibuang dari train + val + test
sebelum tokenization. Label space tetap 3 (0=neg, 1=neu, 2=pos) supaya satu
classification head bisa handle semua aspek; netral hanya muncul untuk aspek
ternary. Saat evaluasi per aspek, baseline metric dihitung HANYA pada label
yang valid untuk aspek tersebut.

================================================================================
LIGHT HYPERPARAMETER SEARCH
================================================================================
Grid kecil di learning rate (3 nilai standar BERT fine-tuning):
  - lr ∈ {2e-5, 3e-5, 5e-5}
Fixed:
  - batch_size = 16, max_len = 128, epochs = 4, warmup_ratio = 0.1,
    weight_decay = 0.01, dropout = 0.1
Early stopping berdasarkan val macro F1 (patience=1). Best model per lr
disimpan sementara; setelah semua lr selesai, best overall disimpan ke
models/indobertweet/ + dievaluasi pada test set.

================================================================================
WEIGHTED CROSS-ENTROPY
================================================================================
Class weights dihitung dari label distribution di TRAIN set saja (bukan val),
menggunakan formula sklearn 'balanced':
  w_c = n_samples / (n_classes * n_samples_in_class_c)
Untuk kelas yang tidak muncul di train (mis. netral di binary aspects setelah
filtering), weight = 0 supaya tidak mempengaruhi loss.

================================================================================
RUNTIME ESTIMATE (Mac MPS / CPU fallback)
================================================================================
~1.500 train samples × 5 aspek = ~7.500 baris sentence-pair.
Per epoch di MPS: ~8-12 menit. 4 epochs × 3 lr = ~2 jam total.
Di CPU murni: bisa 3-4x lebih lama. Disarankan jalankan saat tidak pakai laptop
untuk task lain.

================================================================================
OUTPUT
================================================================================
models/indobertweet/
  ├── best_model/              (state_dict + tokenizer best lr)
  ├── tokenizer/
  └── training_config.json     (lr terpilih, metric val terbaik, hp lengkap)
results/indobertweet/
  ├── metrics.json             (per aspek: macro F1, micro F1, per-class F1, conf matrix)
  ├── summary.csv              (rangkuman tabel untuk laporan)
  ├── search_log.json          (log val F1 per lr per epoch)
  └── predictions_test.csv     (prediksi + label + probabilitas untuk error analysis)
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# =====================================================================
# CONFIG
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_OUT_DIR = PROJECT_ROOT / "models" / "indobertweet"
RESULTS_DIR = PROJECT_ROOT / "results" / "indobertweet"

BASE_MODEL = "indolem/indobertweet-base-uncased"

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY_ASPECTS = {"kualitas_produk", "harga"}

# Label space global: 0=negative, 1=neutral, 2=positive
# CSV memakai label string bahasa Inggris (sumber data), kita map ke ID, lalu
# untuk display di laporan/plot di-translate ke bahasa Indonesia.
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL_EN = {v: k for k, v in LABEL2ID.items()}
ID2LABEL = {0: "negatif", 1: "netral", 2: "positif"}  # untuk display Bahasa Indonesia
NUM_LABELS = 3

# Auxiliary sentences (Sun et al. 2019 style, adaptasi Indonesia)
AUX_SENTENCES = {
    "kualitas_produk": "Bagaimana kualitas produk ini?",
    "harga": "Bagaimana harga produk ini?",
    "pengiriman": "Bagaimana pengiriman produk ini?",
    "layanan_penjual": "Bagaimana layanan penjual produk ini?",
    "kemasan": "Bagaimana kemasan produk ini?",
}

# Hyperparameter search space (light)
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
BATCH_SIZE = 16
MAX_LEN = 128
EPOCHS = 4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
EARLY_STOP_PATIENCE = 1
SEED = 42


# =====================================================================
# UTILS
# =====================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Auto-detect Mac MPS → CUDA → CPU."""
    if torch.backends.mps.is_available():
        print("[device] Mac MPS detected — using GPU acceleration.")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("[device] CUDA detected.")
        return torch.device("cuda")
    print("[device] No GPU detected — falling back to CPU (training akan lambat).")
    return torch.device("cpu")


def validate_columns(df: pd.DataFrame, name: str) -> Dict[str, str]:
    """Defensively detect actual column names; raise helpful error if missing.

    Catatan: 'aux' (sentence B) bersifat OPSIONAL. Jika kolom auxiliary sentence
    sudah disediakan oleh script preprocessing (mis. 'sentence_b'), gunakan itu;
    kalau tidak, fallback ke dictionary AUX_SENTENCES di dataset class.
    """
    expected_candidates = {
        "text": ["sentence_a", "review_clean", "review_text", "text", "review"],
        "aspect": ["aspect", "aspect_name", "kategori_aspek"],
        "sentiment": ["sentiment", "sentiment_label", "label"],
    }
    optional_candidates = {
        "aux": ["sentence_b", "auxiliary_sentence", "aux_sentence"],
    }
    resolved = {}
    for key, candidates in expected_candidates.items():
        found = next((c for c in candidates if c in df.columns), None)
        if found is None:
            raise KeyError(
                f"[{name}] Kolom untuk '{key}' tidak ditemukan. "
                f"Kandidat yang dicoba: {candidates}. "
                f"Kolom aktual di file: {list(df.columns)}"
            )
        resolved[key] = found
    for key, candidates in optional_candidates.items():
        found = next((c for c in candidates if c in df.columns), None)
        if found is not None:
            resolved[key] = found
    print(f"[{name}] kolom: {resolved}  (total baris: {len(df)})")
    return resolved


def load_split(split_name: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Load one split CSV (sentence-pair format)."""
    # Try filename variants
    candidates = [
        DATA_SPLIT_DIR / f"{split_name}_sentence_pair.csv",
        DATA_SPLIT_DIR / f"{split_name}_pair.csv",
        DATA_SPLIT_DIR / f"{split_name}.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"Tidak ditemukan split file untuk '{split_name}'. "
            f"Dicari di: {[str(c) for c in candidates]}"
        )
    df = pd.read_csv(path)
    cols = validate_columns(df, f"{split_name}@{path.name}")
    return df, cols


def apply_opsi_b_filter(df: pd.DataFrame, cols: Dict[str, str], split_label: str) -> pd.DataFrame:
    """Drop neutral samples for BINARY_ASPECTS (konsisten dengan Model 2 LR)."""
    before = len(df)
    aspect_col = cols["aspect"]
    sentiment_col = cols["sentiment"]
    # Cari label netral dari LABEL2ID supaya konsisten apakah datanya "neutral" (EN) atau "netral" (ID)
    neutral_label = next(k for k, v in LABEL2ID.items() if v == 1)
    mask_drop = (
        df[aspect_col].isin(BINARY_ASPECTS) & (df[sentiment_col] == neutral_label)
    )
    n_dropped = mask_drop.sum()
    df_filtered = df.loc[~mask_drop].copy().reset_index(drop=True)
    print(
        f"[opsi-b/{split_label}] drop {n_dropped} '{neutral_label}' di BINARY_ASPECTS "
        f"→ {before} → {len(df_filtered)} baris"
    )
    return df_filtered


MAX_CLASS_WEIGHT = float("inf")  # UNCAPPED — identik dengan config FINAL Model 3
                          # (Subbab 4.2.3.4). Ablation cap=5.0 justru menurunkan
                          # hasil (0.8562 → 0.8321), jadi final Model 3 pakai
                          # balanced weight tanpa cap. Model 4 harus mengikuti agar
                          # perbandingan IndoBERT vs IndoBERTweet apple-to-apple.
                          # (Untuk replikasi ablation capped IndoBERTweet, set 5.0.)


def compute_class_weights(train_labels: List[int]) -> torch.Tensor:
    """sklearn 'balanced' weights dengan cap maksimum; kelas absent → weight 0."""
    counts = np.bincount(train_labels, minlength=NUM_LABELS)
    total = counts.sum()
    weights_raw = np.zeros(NUM_LABELS, dtype=np.float32)
    for c, n in enumerate(counts):
        if n > 0:
            weights_raw[c] = total / (NUM_LABELS * n)
    # Apply cap
    weights = np.minimum(weights_raw, MAX_CLASS_WEIGHT)
    if not np.allclose(weights, weights_raw):
        print(
            f"[class-weights] counts={counts.tolist()}\n"
            f"  raw    : {[round(float(w), 4) for w in weights_raw]}\n"
            f"  capped : {[round(float(w), 4) for w in weights]}  (cap={MAX_CLASS_WEIGHT})"
        )
    else:
        print(
            f"[class-weights] counts={counts.tolist()}  "
            f"weights={[round(float(w), 4) for w in weights]}  (cap={MAX_CLASS_WEIGHT} not triggered)"
        )
    return torch.tensor(weights, dtype=torch.float32)


# =====================================================================
# DATASET
# =====================================================================

class ABSAPairDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cols: Dict[str, str],
        tokenizer,
        max_len: int = MAX_LEN,
    ):
        self.df = df.reset_index(drop=True)
        self.cols = cols
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = str(row[self.cols["text"]])
        aspect = str(row[self.cols["aspect"]])
        sentiment = str(row[self.cols["sentiment"]])

        # Auxiliary sentence sebagai Sentence B
        # Prefer kolom dari preprocessing (sentence_b) → single source of truth.
        # Fallback ke AUX_SENTENCES dictionary kalau kolom tidak ada.
        if "aux" in self.cols:
            aux = str(row[self.cols["aux"]])
        else:
            aux = AUX_SENTENCES.get(aspect)
            if aux is None:
                raise ValueError(f"Aspect tidak dikenal: '{aspect}' (row idx {idx})")

        enc = self.tokenizer(
            text,
            aux,
            max_length=self.max_len,
            padding="max_length",
            truncation="only_first",  # truncate review, jaga aux utuh
            return_tensors="pt",
        )

        label = LABEL2ID.get(sentiment)
        if label is None:
            raise ValueError(f"Label sentimen tidak dikenal: '{sentiment}'")

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        item["aspect_str"] = aspect  # untuk evaluasi per aspek
        return item


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate karena aspect_str adalah string (bukan tensor)."""
    keys_tensor = [k for k in batch[0].keys() if k != "aspect_str"]
    out = {k: torch.stack([b[k] for b in batch]) for k in keys_tensor}
    out["aspect_str"] = [b["aspect_str"] for b in batch]
    return out


# =====================================================================
# TRAIN & EVAL
# =====================================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    loss_fn,
    device,
    epoch: int,
    log_every: int = 50,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = len(loader)
    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(outputs.logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        if (step + 1) % log_every == 0:
            print(
                f"  epoch {epoch}  step {step+1}/{n_batches}  "
                f"loss={loss.item():.4f}  lr={scheduler.get_last_lr()[0]:.2e}"
            )
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    split_name: str = "val",
) -> Dict:
    """Return overall macro F1 (across all aspects) + per-aspect breakdown."""
    model.eval()
    all_preds, all_labels, all_aspects, all_probs = [], [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].cpu().numpy()
        aspects = batch["aspect_str"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
        all_aspects.extend(aspects)
        all_probs.extend(probs.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_aspects = np.array(all_aspects)
    all_probs = np.array(all_probs)

    # Overall macro F1 (semua sample, semua label) → digunakan untuk early stopping
    overall_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    overall_micro = f1_score(all_labels, all_preds, average="micro", zero_division=0)

    # Per-aspect breakdown
    per_aspect = {}
    macro_per_aspect_list = []
    for asp in ASPECTS:
        mask = all_aspects == asp
        if mask.sum() == 0:
            continue
        y_true = all_labels[mask]
        y_pred = all_preds[mask]
        valid_labels = (
            [0, 1, 2] if asp in TERNARY_ASPECTS else [0, 2]
        )  # binary: skip netral
        macro = f1_score(y_true, y_pred, average="macro", labels=valid_labels, zero_division=0)
        micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
        precision, recall, f1_arr, support = precision_recall_fscore_support(
            y_true, y_pred, labels=valid_labels, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=valid_labels).tolist()
        per_aspect[asp] = {
            "task_type": "ternary" if asp in TERNARY_ASPECTS else "binary",
            "n_samples": int(mask.sum()),
            "macro_f1": float(macro),
            "micro_f1": float(micro),
            "per_class_f1": {
                ID2LABEL[lbl]: float(f1_arr[i]) for i, lbl in enumerate(valid_labels)
            },
            "per_class_precision": {
                ID2LABEL[lbl]: float(precision[i]) for i, lbl in enumerate(valid_labels)
            },
            "per_class_recall": {
                ID2LABEL[lbl]: float(recall[i]) for i, lbl in enumerate(valid_labels)
            },
            "per_class_support": {
                ID2LABEL[lbl]: int(support[i]) for i, lbl in enumerate(valid_labels)
            },
            "confusion_matrix": cm,
            "confusion_labels": [ID2LABEL[l] for l in valid_labels],
        }
        macro_per_aspect_list.append(macro)

    avg_macro_per_aspect = (
        float(np.mean(macro_per_aspect_list)) if macro_per_aspect_list else 0.0
    )

    print(
        f"[eval/{split_name}] overall macro_f1={overall_macro:.4f}  "
        f"avg_macro_per_aspect={avg_macro_per_aspect:.4f}"
    )
    for asp, m in per_aspect.items():
        print(
            f"  - {asp:18s} ({m['task_type']:7s})  "
            f"macro_f1={m['macro_f1']:.4f}  n={m['n_samples']}"
        )

    return {
        "overall_macro_f1": float(overall_macro),
        "overall_micro_f1": float(overall_micro),
        "avg_macro_per_aspect": avg_macro_per_aspect,
        "per_aspect": per_aspect,
        "predictions": all_preds.tolist(),
        "labels": all_labels.tolist(),
        "aspects": all_aspects.tolist(),
        "probs": all_probs.tolist(),
    }


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def main(args):
    set_seed(SEED)
    device = get_device()

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("\n=== Loading splits ===")
    train_df, cols = load_split("train")
    val_df, _ = load_split("val")
    test_df, _ = load_split("test")

    print("\n=== Applying Opsi B filter (drop neutral di binary aspects) ===")
    train_df = apply_opsi_b_filter(train_df, cols, "train")
    val_df = apply_opsi_b_filter(val_df, cols, "val")
    test_df = apply_opsi_b_filter(test_df, cols, "test")

    # --- Tokenizer ---
    print(f"\n=== Loading tokenizer & base model ({BASE_MODEL}) ===")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    train_ds = ABSAPairDataset(train_df, cols, tokenizer)
    val_ds = ABSAPairDataset(val_df, cols, tokenizer)
    test_ds = ABSAPairDataset(test_df, cols, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    # --- Class weights from TRAIN only ---
    train_labels = [LABEL2ID[s] for s in train_df[cols["sentiment"]]]
    class_weights = compute_class_weights(train_labels).to(device)

    # --- Hyperparameter search loop ---
    search_log = []
    best_overall = {"lr": None, "val_macro": -1.0, "state_dict": None}

    for lr in LEARNING_RATES:
        print(f"\n{'='*60}\n=== TRAINING dengan lr={lr} ===\n{'='*60}")
        set_seed(SEED)  # reset seed tiap run supaya fair

        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=NUM_LABELS
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY
        )
        total_steps = len(train_loader) * EPOCHS
        warmup_steps = int(WARMUP_RATIO * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)

        run_log = {"lr": lr, "epochs": []}
        best_val_run = -1.0
        best_state_run = None
        patience_counter = 0

        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            train_loss = train_one_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, device, epoch
            )
            val_metrics = evaluate(model, val_loader, device, split_name=f"val/ep{epoch}")
            elapsed = time.time() - t0

            run_log["epochs"].append(
                {
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_overall_macro_f1": val_metrics["overall_macro_f1"],
                    "val_avg_macro_per_aspect": val_metrics["avg_macro_per_aspect"],
                    "elapsed_sec": float(elapsed),
                }
            )
            print(
                f"[summary/lr={lr}/ep{epoch}] "
                f"train_loss={train_loss:.4f}  "
                f"val_macro={val_metrics['overall_macro_f1']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Early stopping pakai overall_macro
            current_val = val_metrics["overall_macro_f1"]
            if current_val > best_val_run:
                best_val_run = current_val
                best_state_run = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter > EARLY_STOP_PATIENCE:
                    print(f"[early-stop] lr={lr}: tidak ada improvement {EARLY_STOP_PATIENCE+1} epoch.")
                    break

        run_log["best_val_macro_f1"] = best_val_run
        search_log.append(run_log)

        if best_val_run > best_overall["val_macro"]:
            best_overall = {
                "lr": lr,
                "val_macro": best_val_run,
                "state_dict": best_state_run,
            }
            print(f"[search] lr={lr} → BEST so far (val_macro={best_val_run:.4f})")

        # Free memory
        del model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"=== SEARCH SELESAI: best lr={best_overall['lr']}, "
          f"val_macro_f1={best_overall['val_macro']:.4f}")
    print(f"{'='*60}")

    # --- Reload best model & evaluate on test ---
    print("\n=== Memuat ulang best model untuk evaluasi test ===")
    final_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=NUM_LABELS
    ).to(device)
    final_model.load_state_dict(best_overall["state_dict"])

    test_metrics = evaluate(final_model, test_loader, device, split_name="test")

    # --- Save artifacts ---
    print(f"\n=== Menyimpan model dan hasil ke {MODEL_OUT_DIR} & {RESULTS_DIR} ===")
    best_dir = MODEL_OUT_DIR / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    final_model.save_pretrained(best_dir)
    tokenizer.save_pretrained(MODEL_OUT_DIR / "tokenizer")

    training_config = {
        "base_model": BASE_MODEL,
        "task": "ABSA (unified sentence-pair, Opsi B adaptive)",
        "best_lr": best_overall["lr"],
        "best_val_macro_f1": best_overall["val_macro"],
        "test_overall_macro_f1": test_metrics["overall_macro_f1"],
        "test_avg_macro_per_aspect": test_metrics["avg_macro_per_aspect"],
        "hyperparameters": {
            "learning_rates_searched": LEARNING_RATES,
            "batch_size": BATCH_SIZE,
            "max_len": MAX_LEN,
            "epochs": EPOCHS,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "seed": SEED,
            "max_class_weight": (None if np.isinf(MAX_CLASS_WEIGHT) else MAX_CLASS_WEIGHT),
        },
        "class_weights": class_weights.cpu().tolist(),
        "label_mapping": LABEL2ID,
        "binary_aspects": list(BINARY_ASPECTS),
        "ternary_aspects": list(TERNARY_ASPECTS),
    }
    with open(MODEL_OUT_DIR / "training_config.json", "w") as f:
        json.dump(training_config, f, indent=2)

    # Save metrics
    metrics_out = {
        "test": {
            "overall_macro_f1": test_metrics["overall_macro_f1"],
            "overall_micro_f1": test_metrics["overall_micro_f1"],
            "avg_macro_per_aspect": test_metrics["avg_macro_per_aspect"],
            "per_aspect": test_metrics["per_aspect"],
        },
        "best_val_macro_f1": best_overall["val_macro"],
        "best_lr": best_overall["lr"],
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    with open(RESULTS_DIR / "search_log.json", "w") as f:
        json.dump(search_log, f, indent=2)

    # Save summary CSV (untuk laporan Tabel 4.x)
    summary_rows = []
    for asp, m in test_metrics["per_aspect"].items():
        summary_rows.append(
            {
                "aspect": asp,
                "task_type": m["task_type"],
                "n_test": m["n_samples"],
                "macro_f1": m["macro_f1"],
                "micro_f1": m["micro_f1"],
                "f1_negatif": m["per_class_f1"].get("negatif", float("nan")),
                "f1_netral": m["per_class_f1"].get("netral", float("nan")),
                "f1_positif": m["per_class_f1"].get("positif", float("nan")),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.loc["mean"] = {
        "aspect": "RATA-RATA",
        "task_type": "-",
        "n_test": summary_df["n_test"].sum(),
        "macro_f1": summary_df["macro_f1"].mean(),
        "micro_f1": summary_df["micro_f1"].mean(),
        "f1_negatif": summary_df["f1_negatif"].mean(),
        "f1_netral": summary_df["f1_netral"].dropna().mean()
        if summary_df["f1_netral"].notna().any() else float("nan"),
        "f1_positif": summary_df["f1_positif"].mean(),
    }
    summary_df.to_csv(RESULTS_DIR / "summary.csv", index=False)

    # Save predictions for error analysis
    pred_df = pd.DataFrame(
        {
            "aspect": test_metrics["aspects"],
            "label": [ID2LABEL[l] for l in test_metrics["labels"]],
            "pred": [ID2LABEL[p] for p in test_metrics["predictions"]],
            "prob_negatif": [p[0] for p in test_metrics["probs"]],
            "prob_netral": [p[1] for p in test_metrics["probs"]],
            "prob_positif": [p[2] for p in test_metrics["probs"]],
        }
    )
    # Tambahkan teks review untuk inspeksi error (urut sesuai test_df setelah filter)
    pred_df["review_clean"] = test_df[cols["text"]].values
    pred_df["correct"] = pred_df["label"] == pred_df["pred"]
    pred_df.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)

    print(f"\n✅ Selesai. Hasil tersimpan di:\n  - {MODEL_OUT_DIR}\n  - {RESULTS_DIR}\n")
    print(f"Test overall macro F1     : {test_metrics['overall_macro_f1']:.4f}")
    print(f"Test avg macro per-aspect : {test_metrics['avg_macro_per_aspect']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune IndoBERTweet untuk ABSA (Model 4)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Sanity check: load data + tokenizer, tampilkan beberapa contoh, lalu exit.",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("=== DRY RUN ===")
        train_df, cols = load_split("train")
        train_df = apply_opsi_b_filter(train_df, cols, "train")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        ds = ABSAPairDataset(train_df.head(3), cols, tokenizer)
        for i in range(len(ds)):
            item = ds[i]
            text = tokenizer.decode(item["input_ids"], skip_special_tokens=False)
            print(f"\n--- contoh {i} ---")
            print(f"aspect : {item['aspect_str']}")
            print(f"label  : {ID2LABEL[item['labels'].item()]}")
            print(f"input  : {text[:200]}...")
        print("\nDry run OK. Hapus --dry-run untuk training penuh.")
    else:
        main(args)