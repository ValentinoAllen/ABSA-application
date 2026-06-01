"""
Model 3/4 — BERT Fine-tuned ACD+ASC (4 kelas: negative/neutral/positive/tidak_disebut)
COMP6885001 — NLP / ABSA E-Commerce Indonesia

REDO penuh: dari ASC-only menjadi ACD+ASC. Setiap (ulasan, aspek) pair diberi label
4-kelas; aspek absen -> `tidak_disebut` (KELAS TERSENDIRI, bukan negatif).

Engine ini dipakai bersama oleh IndoBERT & IndoBERTweet (lihat train_indobertweet_acd.py)
via argumen --base-model / --tag.  TIDAK menimpa artefak lama: output ke
models/<tag>_acd/ dan results/<tag>_acd/.

Penanganan imbalance `tidak_disebut` (~74% baris) — dua strategi, DIPILIH via VAL saja:
  (i)  weighted  : data penuh + weighted-CE 'balanced' (cap)
  (ii) subsample : subsample tidak_disebut di TRAIN ke rasio ~2:1 vs mentioned, lalu weighted-CE

Light LR search {2e-5, 3e-5, 5e-5}. Early stopping pada VAL combined =
0.5*(ACD macro-F1 + ASC macro-F1). TEST tidak pernah disentuh untuk seleksi.

Jalankan:  python scripts/train_indobert_acd.py            # indobert
           python scripts/train_indobertweet_acd.py        # indobertweet (wrapper)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "processed" / "splits_acd"

ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
BINARY_ASPECTS = {"pengiriman", "layanan_penjual", "kemasan"}
TERNARY_ASPECTS = {"kualitas_produk", "harga"}

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2, "tidak_disebut": 3}
ID2LABEL = {0: "negatif", 1: "netral", 2: "positif", 3: "tidak_disebut"}
SENT_IDS = {0, 1, 2}
NONE_ID = 3
NUM_LABELS = 4

# hyperparams
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
BATCH_SIZE = 16
MAX_LEN = 128
EPOCHS = 4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
EARLY_STOP_PATIENCE = 1
SEED = 42
MAX_CLASS_WEIGHT = 10.0
SUBSAMPLE_NONE_RATIO = 2.0  # none : mentioned di TRAIN untuk strategi 'subsample'


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_pair(split: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"{split}_pair.csv")
    df["label_id"] = df["label"].map(LABEL2ID)
    assert df["label_id"].notna().all(), "label tak dikenal"
    df["is_implicit"] = df["is_implicit"].astype(bool)
    return df


class ACDDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=MAX_LEN):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = self.tok(str(r["sentence_a"]), str(r["sentence_b"]),
                       max_length=self.max_len, padding="max_length",
                       truncation="only_first", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(r["label_id"]), dtype=torch.long)
        item["aspect_str"] = r["aspect"]
        item["is_implicit"] = bool(r["is_implicit"])
        return item


def collate(batch):
    keys = [k for k in batch[0] if k not in ("aspect_str", "is_implicit")]
    out = {k: torch.stack([b[k] for b in batch]) for k in keys}
    out["aspect_str"] = [b["aspect_str"] for b in batch]
    out["is_implicit"] = [b["is_implicit"] for b in batch]
    return out


def subsample_none(df: pd.DataFrame, ratio: float, seed=SEED) -> pd.DataFrame:
    mentioned = df[df["label_id"] != NONE_ID]
    none = df[df["label_id"] == NONE_ID]
    keep_n = min(len(none), int(round(ratio * len(mentioned))))
    none_keep = none.sample(n=keep_n, random_state=seed)
    out = pd.concat([mentioned, none_keep]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out


def class_weights(label_ids: List[int]) -> torch.Tensor:
    counts = np.bincount(label_ids, minlength=NUM_LABELS)
    total = counts.sum()
    w = np.zeros(NUM_LABELS, dtype=np.float32)
    for c, n in enumerate(counts):
        if n > 0:
            w[c] = total / (NUM_LABELS * n)
    w = np.minimum(w, MAX_CLASS_WEIGHT)
    return torch.tensor(w, dtype=torch.float32), counts


# ------------------- metrics -------------------
def compute_metrics(labels, preds, aspects, implicit) -> Dict:
    labels = np.array(labels); preds = np.array(preds)
    aspects = np.array(aspects); implicit = np.array(implicit)

    # ACD: mentioned(=label in 0,1,2) vs tidak_disebut(=3). positif kelas = 'mentioned'
    gold_men = (labels != NONE_ID).astype(int)
    pred_men = (preds != NONE_ID).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        gold_men, pred_men, labels=[1, 0], average=None, zero_division=0)
    acd_macro = f1_score(gold_men, pred_men, average="macro", zero_division=0)
    cm_acd = confusion_matrix(gold_men, pred_men, labels=[1, 0]).tolist()  # rows/cols: mentioned, none
    # recall mentioned dipecah eksplisit vs implisit
    men_mask = labels != NONE_ID
    expl_mask = men_mask & (~implicit)
    impl_mask = men_mask & (implicit)
    def rec(mask):
        if mask.sum() == 0:
            return float("nan"), 0
        return float((preds[mask] != NONE_ID).mean()), int(mask.sum())
    rec_expl, n_expl = rec(expl_mask)
    rec_impl, n_impl = rec(impl_mask)

    acd = {
        "mentioned_precision": float(p[0]), "mentioned_recall": float(r[0]), "mentioned_f1": float(f[0]),
        "none_precision": float(p[1]), "none_recall": float(r[1]), "none_f1": float(f[1]),
        "macro_f1": float(acd_macro),
        "confusion_mentioned_none": cm_acd,
        "recall_explicit": rec_expl, "n_explicit": n_expl,
        "recall_implicit": rec_impl, "n_implicit": n_impl,
    }

    # ASC: macro-F1 sentimen pada gold-mentioned saja (per aspek, valid labels)
    asc_per_aspect = {}
    asc_list = []
    for asp in ASPECTS:
        m = (aspects == asp) & men_mask
        if m.sum() == 0:
            continue
        valid = [0, 1, 2] if asp in TERNARY_ASPECTS else [0, 2]
        yt = labels[m]; yp = preds[m]
        macro = f1_score(yt, yp, average="macro", labels=valid, zero_division=0)
        # gated: pada baris yg pred juga mentioned
        gated_mask = m & (preds != NONE_ID)
        gated_acc = float((labels[gated_mask] == preds[gated_mask]).mean()) if gated_mask.sum() else float("nan")
        asc_per_aspect[asp] = {"macro_f1": float(macro), "n_mentioned": int(m.sum()),
                               "gated_acc": gated_acc, "pred_none_on_mentioned": int((yp == NONE_ID).sum())}
        asc_list.append(macro)
    asc_macro = float(np.mean(asc_list)) if asc_list else 0.0

    # ACD per aspek
    acd_per_aspect = {}
    for asp in ASPECTS:
        m = aspects == asp
        gm = (labels[m] != NONE_ID).astype(int); pm = (preds[m] != NONE_ID).astype(int)
        acd_per_aspect[asp] = {
            "mentioned_f1": float(f1_score(gm, pm, pos_label=1, zero_division=0)),
            "mentioned_recall": float(precision_recall_fscore_support(gm, pm, labels=[1], average=None, zero_division=0)[1][0]),
            "mentioned_precision": float(precision_recall_fscore_support(gm, pm, labels=[1], average=None, zero_division=0)[0][0]),
            "n_mentioned": int((labels[m] != NONE_ID).sum()), "n_total": int(m.sum()),
        }

    overall_macro4 = f1_score(labels, preds, average="macro", zero_division=0)
    combined = 0.5 * (acd_macro + asc_macro)
    return {
        "acd": acd, "acd_per_aspect": acd_per_aspect,
        "asc_macro_f1": asc_macro, "asc_per_aspect": asc_per_aspect,
        "overall_macro_f1_4class": float(overall_macro4),
        "val_combined": float(combined),
    }


@torch.no_grad()
def run_inference(model, df, tokenizer, device, sentence_b_override=None):
    """Return preds, probs untuk df. sentence_b_override: list/str ganti aux (utk ablation)."""
    model.eval()
    preds, probs = [], []
    sa = df["sentence_a"].astype(str).tolist()
    if sentence_b_override is None:
        sb = df["sentence_b"].astype(str).tolist()
    elif isinstance(sentence_b_override, str):
        sb = [sentence_b_override] * len(df)
    else:
        sb = list(sentence_b_override)
    for i in range(0, len(sa), 64):
        enc = tokenizer(sa[i:i+64], sb[i:i+64], max_length=MAX_LEN, padding="max_length",
                        truncation="only_first", return_tensors="pt").to(device)
        logit = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        pr = torch.softmax(logit, -1).cpu().numpy()
        probs.append(pr); preds.extend(pr.argmax(-1).tolist())
    return np.array(preds), np.concatenate(probs, 0)


def evaluate(model, df, tokenizer, device) -> Dict:
    preds, probs = run_inference(model, df, tokenizer, device)
    m = compute_metrics(df["label_id"].values, preds, df["aspect"].values, df["is_implicit"].values)
    m["_preds"] = preds.tolist()
    m["_probs"] = probs.tolist()
    return m


def train_one_epoch(model, loader, opt, sched, loss_fn, device):
    model.train(); tot = 0.0
    for batch in loader:
        ids = batch["input_ids"].to(device); am = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)
        out = model(input_ids=ids, attention_mask=am)
        loss = loss_fn(out.logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        tot += loss.item()
    return tot / max(len(loader), 1)


def train_run(base_model, train_df, val_df, tokenizer, device, lr, strategy):
    """Train satu konfigurasi; return (best_val_metrics, best_state_dict)."""
    set_seed(SEED)
    if strategy == "subsample":
        tr = subsample_none(train_df, SUBSAMPLE_NONE_RATIO)
    else:
        tr = train_df
    cw, counts = class_weights(tr["label_id"].tolist())
    cw = cw.to(device)

    ds = ACDDataset(tr, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=NUM_LABELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    total_steps = len(loader) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO*total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    best = {"val_combined": -1.0, "state": None, "metrics": None, "epoch": 0}
    patience = 0
    print(f"  [{strategy}/lr={lr}] train_rows={len(tr)} counts(neg,neu,pos,none)={counts.tolist()} "
          f"weights={[round(float(x),2) for x in cw.cpu()]}")
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tl = train_one_epoch(model, loader, opt, sched, loss_fn, device)
        vm = evaluate(model, val_df, tokenizer, device)
        dt = time.time() - t0
        print(f"    ep{ep} loss={tl:.3f} | VAL acd_f1={vm['acd']['macro_f1']:.4f} "
              f"asc_f1={vm['asc_macro_f1']:.4f} combined={vm['val_combined']:.4f} "
              f"men_P={vm['acd']['mentioned_precision']:.3f} men_R={vm['acd']['mentioned_recall']:.3f} ({dt:.0f}s)")
        if vm["val_combined"] > best["val_combined"]:
            best = {"val_combined": vm["val_combined"],
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "metrics": vm, "epoch": ep}
            patience = 0
        else:
            patience += 1
            if patience > EARLY_STOP_PATIENCE:
                print("    early-stop"); break
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return best


def aspect_shuffle_gate(model, df, tokenizer, device, seed=SEED):
    """Agreement BENAR vs ACAK (sentence_b aspek lain). Untuk model conditioning, harus TURUN."""
    rng = random.Random(seed)
    aux_by_aspect = {a: df[df["aspect"] == a]["sentence_b"].iloc[0] for a in ASPECTS}
    wrong_sb = []
    for a in df["aspect"]:
        cand = [x for x in ASPECTS if x != a]
        wrong_sb.append(aux_by_aspect[rng.choice(cand)])
    pred_correct, _ = run_inference(model, df, tokenizer, device)
    pred_wrong, _ = run_inference(model, df, tokenizer, device, sentence_b_override=wrong_sb)
    gold = df["label_id"].values
    agree = float((pred_correct == pred_wrong).mean())
    # akurasi 4-kelas
    acc_correct = float((pred_correct == gold).mean())
    acc_wrong = float((pred_wrong == gold).mean())
    # khusus: pada baris yg BENAR-nya tidak_disebut utk aspek X, apakah aspek acak mengubah?
    return {"agreement_correct_vs_wrong": agree,
            "acc4_correct": acc_correct, "acc4_wrong": acc_wrong,
            "n_rows": int(len(df))}


def main(base_model: str, tag: str):
    device = get_device()
    print(f"=== [FASE 2] Train ACD 4-kelas | base={base_model} tag={tag} | device={device} ===")
    out_model = PROJECT_ROOT / "models" / f"{tag}_acd"
    out_res = PROJECT_ROOT / "results" / f"{tag}_acd"
    out_model.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)

    train_df = load_pair("train"); val_df = load_pair("val")
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # ---- Grid: strategi × lr, SELEKSI via VAL ----
    search = []
    global_best = {"val_combined": -1.0, "state": None, "metrics": None, "strategy": None, "lr": None}
    for strategy in ["weighted", "subsample"]:
        for lr in LEARNING_RATES:
            best = train_run(base_model, train_df, val_df, tokenizer, device, lr, strategy)
            rec = {"strategy": strategy, "lr": lr, "best_epoch": best["epoch"],
                   "val_combined": best["val_combined"],
                   "val_acd_macro_f1": best["metrics"]["acd"]["macro_f1"],
                   "val_asc_macro_f1": best["metrics"]["asc_macro_f1"],
                   "val_mentioned_precision": best["metrics"]["acd"]["mentioned_precision"],
                   "val_mentioned_recall": best["metrics"]["acd"]["mentioned_recall"],
                   "val_recall_implicit": best["metrics"]["acd"]["recall_implicit"],
                   "val_recall_explicit": best["metrics"]["acd"]["recall_explicit"]}
            search.append(rec)
            if best["val_combined"] > global_best["val_combined"]:
                global_best = {**best, "strategy": strategy, "lr": lr}

    print("\n=== RINGKAS SEARCH (VAL) ===")
    sdf = pd.DataFrame(search)
    print(sdf.to_string(index=False))

    chosen = {"strategy": global_best["strategy"], "lr": global_best["lr"],
              "val_combined": global_best["val_combined"]}
    print(f"\n>>> TERPILIH (by VAL combined): strategy={chosen['strategy']} lr={chosen['lr']} "
          f"val_combined={chosen['val_combined']:.4f}")

    # ---- Simpan model terpilih (tanpa retrain; pakai state terbaik) ----
    final = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=NUM_LABELS)
    final.config.id2label = {int(k): v for k, v in ID2LABEL.items()}
    final.config.label2id = {v: int(k) for k, v in ID2LABEL.items()}
    final.load_state_dict(global_best["state"])
    final.to(device)
    (out_model / "best_model").mkdir(parents=True, exist_ok=True)
    final.save_pretrained(out_model / "best_model")
    tokenizer.save_pretrained(out_model / "tokenizer")

    # ---- Aspect-shuffle GATE (VAL utama + TEST utk banding ke ~99% lama; read-only) ----
    gate_val = aspect_shuffle_gate(final, val_df, tokenizer, device)
    test_df = load_pair("test")
    gate_test = aspect_shuffle_gate(final, test_df, tokenizer, device)
    print("\n=== ASPECT-SHUFFLE GATE ===")
    print(f"  VAL : agreement(benar vs acak)={gate_val['agreement_correct_vs_wrong']:.4f} "
          f"acc4 benar={gate_val['acc4_correct']:.4f} acak={gate_val['acc4_wrong']:.4f}")
    print(f"  TEST: agreement(benar vs acak)={gate_test['agreement_correct_vs_wrong']:.4f} "
          f"acc4 benar={gate_test['acc4_correct']:.4f} acak={gate_test['acc4_wrong']:.4f}")
    print(f"  (model lama ~0.99 agreement → conditioning bila TURUN signifikan)")

    # ---- VAL metrics lengkap utk model terpilih (TEST disimpan utuh; tidak dilaporkan utk seleksi) ----
    val_full = global_best["metrics"]

    config = {
        "base_model": base_model, "tag": tag, "num_labels": NUM_LABELS,
        "label_mapping": LABEL2ID, "chosen": chosen,
        "hyperparameters": {"lr_searched": LEARNING_RATES, "batch_size": BATCH_SIZE,
                            "max_len": MAX_LEN, "epochs": EPOCHS, "seed": SEED,
                            "max_class_weight": MAX_CLASS_WEIGHT, "subsample_ratio": SUBSAMPLE_NONE_RATIO},
        "search_val": search,
        "aspect_shuffle_gate": {"val": gate_val, "test": gate_test},
    }
    with open(out_model / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    # results json (VAL only untuk seleksi; gate val+test)
    val_clean = {k: v for k, v in val_full.items() if not k.startswith("_")}
    with open(out_res / "val_metrics.json", "w") as f:
        json.dump(val_clean, f, indent=2)
    with open(out_res / "search_log.json", "w") as f:
        json.dump(search, f, indent=2)
    with open(out_res / "aspect_shuffle_gate.json", "w") as f:
        json.dump({"val": gate_val, "test": gate_test}, f, indent=2)

    print(f"\n✅ Model tersimpan: {out_model}/best_model  | results: {out_res}")
    # ringkas ACD/ASC val terpilih
    acd = val_full["acd"]
    print("\n=== VAL (model terpilih) ===")
    print(f"  ACD  macro-F1={acd['macro_f1']:.4f}  mentioned P={acd['mentioned_precision']:.3f} "
          f"R={acd['mentioned_recall']:.3f} F1={acd['mentioned_f1']:.3f}")
    print(f"       recall eksplisit={acd['recall_explicit']:.3f} (n={acd['n_explicit']}) "
          f"| recall IMPLISIT={acd['recall_implicit']:.3f} (n={acd['n_implicit']})")
    print(f"       confusion [mentioned,none]x[mentioned,none]={acd['confusion_mentioned_none']}")
    print(f"  ASC  macro-F1(gold-mentioned)={val_full['asc_macro_f1']:.4f}")
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="indobenchmark/indobert-base-p1")
    ap.add_argument("--tag", default="indobert")
    a = ap.parse_args()
    main(a.base_model, a.tag)
