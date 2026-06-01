"""
Mesin inferensi ABSA.

Dua jenis predictor:
  - BertAbsaPredictor  : model unified (IndoBERT / IndoBERTweet). Satu ulasan
                         dipasangkan dengan 5 auxiliary sentence -> 1 forward pass
                         batch -> sentimen per aspek.
  - TfidfAbsaPredictor : model klasik per-aspek (SVM / LR), 1 .pkl per aspek.
                         Bersifat best-effort; sesuaikan jika format serialisasi
                         berbeda (lihat catatan di kelasnya).

Model kini ACD 4-kelas: selain sentimen, aspek yang tidak disebut di ulasan
diprediksi sebagai `tidak_disebut` (kontrak return predict() TIDAK berubah).

Semua predictor mengembalikan struktur seragam:
    {
      "<aspect>": {
          "sentiment": "positif|negatif|netral|tidak_disebut",
          "confidence": float (0..1),
          "probs": {"positif": .., "netral": .., "negatif": .., "tidak_disebut": ..},
          "task": "ternary|binary",
      }, ...
    }
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

from config import (
    ASPECTS,
    AUX_SENTENCES,
    MAX_SEQ_LENGTH,
    SENTIMENT_FALLBACK_ID2LABEL,
    TASK_TYPE,
)
from text_preprocessing import preprocess

_VALID_SENTIMENTS = {"positif", "negatif", "netral"}
NONE_LABEL = "tidak_disebut"          # kelas ACD: aspek tidak disebut di ulasan
_ALL_LABELS = _VALID_SENTIMENTS | {NONE_LABEL}

# Label TF-IDF disimpan dalam bahasa Inggris (negative/neutral/positive),
# BERT id2label sudah bahasa Indonesia. Map keduanya ke label app (Indonesia).
_EN2ID = {
    "negative": "negatif", "neutral": "netral", "positive": "positif",
    "tidak_disebut": "tidak_disebut",
}


def _normalise_label(raw) -> str:
    """Petakan label apa pun (str/int) ke positif/negatif/netral/tidak_disebut."""
    s = str(raw).strip().lower()
    if s in _ALL_LABELS:
        return s
    if s in _EN2ID:
        return _EN2ID[s]
    # angka -> pakai fallback id2label (4-kelas, termasuk 3 -> tidak_disebut)
    try:
        return SENTIMENT_FALLBACK_ID2LABEL[int(float(s))]
    except Exception:
        return s


def _pick_sentiment(probs: Dict[str, float], task: str):
    """Tentukan label & confidence.

    Untuk aspek binary (pengiriman/layanan_penjual/kemasan) kelas NETRAL diabaikan
    sesuai Opsi B — TAPI kelas `tidak_disebut` (ACD) DIPERTAHANKAN, supaya aspek yang
    tidak disebut tetap bisa terdeteksi dan tidak dipaksa jadi sentimen.
    """
    usable = dict(probs)
    if task == "binary":
        usable.pop("netral", None)   # hanya buang netral; tidak_disebut tetap kandidat
    if not usable:
        usable = dict(probs)
    label = max(usable, key=usable.get)
    return label, float(usable[label])


# ===========================================================================
# BERT (unified sentence-pair)
# ===========================================================================
class BertAbsaPredictor:
    name_type = "bert"

    def __init__(self, model_path: Path, max_len: int = MAX_SEQ_LENGTH):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Folder model tidak ditemukan: {model_path}\n"
                "Pastikan checkpoint HuggingFace tersimpan di sana "
                "(config.json, tokenizer, dan bobot model)."
            )

        # Layout hasil training (lihat scripts/train_indobert.py:617-620):
        #   <model_path>/best_model/  -> config.json + bobot (model.safetensors)
        #   <model_path>/tokenizer/   -> tokenizer.json / tokenizer_config.json
        # Bobot & tokenizer disimpan di SUBFOLDER terpisah, jadi from_pretrained
        # tidak boleh diarahkan ke <model_path> langsung. Tetap dukung layout
        # "flat" (semua file di <model_path>) untuk fleksibilitas.
        self.model_dir = self._resolve_subdir(
            model_path, ["config.json"], ["best_model"]
        )
        self.tokenizer_dir = self._resolve_subdir(
            model_path,
            ["tokenizer_config.json", "tokenizer.json", "vocab.txt"],
            ["tokenizer", "best_model"],
        )

        self.torch = torch
        self.device = self._pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.tokenizer_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir)
        ).to(self.device)
        self.model.eval()
        self.max_len = max_len
        self.id2label, self.label_source = self._resolve_labels()

    @staticmethod
    def _resolve_subdir(base: Path, markers, candidates) -> Path:
        """Kembalikan folder yang memuat salah satu file di `markers`.

        Coba `base` langsung dulu (checkpoint flat), lalu subfolder kandidat
        (mis. best_model/, tokenizer/). Kalau tak ada yang cocok, kembalikan
        `base` apa adanya supaya from_pretrained melempar error informatif.
        """
        def has_marker(d: Path) -> bool:
            return any((d / m).exists() for m in markers)

        if has_marker(base):
            return base
        for sub in candidates:
            if has_marker(base / sub):
                return base / sub
        return base

    def _pick_device(self):
        torch = self.torch
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _resolve_labels(self):
        """Utamakan id2label dari config model; fallback ke konstanta jika generik."""
        cfg = getattr(self.model, "config", None)
        id2label = getattr(cfg, "id2label", None) if cfg else None
        if id2label:
            mapped = {int(k): _normalise_label(v) for k, v in id2label.items()}
            looks_generic = any(str(v).lower().startswith("label_") for v in id2label.values())
            covers_all = _VALID_SENTIMENTS.issubset(set(mapped.values()))
            if (not looks_generic) and covers_all:
                return mapped, "model.config.id2label"
        return dict(SENTIMENT_FALLBACK_ID2LABEL), "fallback (config.py) — VERIFIKASI urutan!"

    def predict(self, review_raw: str) -> Dict[str, dict]:
        torch = self.torch
        clean = preprocess(review_raw)

        sent_a = [clean] * len(ASPECTS)
        sent_b = [AUX_SENTENCES[a] for a in ASPECTS]

        enc = self.tokenizer(
            sent_a,
            sent_b,
            truncation="only_first",
            max_length=self.max_len,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            prob_matrix = torch.softmax(logits, dim=-1).cpu().numpy()

        results = {}
        for i, aspect in enumerate(ASPECTS):
            probs = {
                _normalise_label(self.id2label.get(j, str(j))): float(prob_matrix[i][j])
                for j in range(prob_matrix.shape[1])
            }
            # pastikan keempat kunci ada (3 sentimen + tidak_disebut/ACD)
            for s in _ALL_LABELS:
                probs.setdefault(s, 0.0)
            task = TASK_TYPE[aspect]
            label, conf = _pick_sentiment(probs, task)
            results[aspect] = {
                "sentiment": label,
                "confidence": conf,
                "probs": probs,
                "task": task,
            }
        return results

    def _row_to_result(self, prob_vec, aspect: str) -> dict:
        """Bangun satu dict aspek dari vektor probabilitas — struktur SAMA predict()."""
        probs = {
            _normalise_label(self.id2label.get(j, str(j))): float(prob_vec[j])
            for j in range(len(prob_vec))
        }
        for s in _ALL_LABELS:
            probs.setdefault(s, 0.0)
        task = TASK_TYPE[aspect]
        label, conf = _pick_sentiment(probs, task)
        return {"sentiment": label, "confidence": conf, "probs": probs, "task": task}

    def predict_batch(self, reviews, chunk_size: int = 16, progress=None):
        """Inferensi batch (ADITIF). Tiap chunk = chunk_size review × 5 aspek = 1 forward pass.

        Return: list[dict] sepanjang `reviews`, tiap elemen IDENTIK struktur predict().
        `progress(done, total)` opsional dipanggil per chunk untuk progress bar.
        """
        torch = self.torch
        cleans = [preprocess(r) for r in reviews]
        n = len(reviews)
        n_aspect = len(ASPECTS)
        out: list = [None] * n
        for start in range(0, n, chunk_size):
            chunk = cleans[start:start + chunk_size]
            sent_a, sent_b = [], []
            for c in chunk:
                for a in ASPECTS:
                    sent_a.append(c)
                    sent_b.append(AUX_SENTENCES[a])
            enc = self.tokenizer(
                sent_a, sent_b, truncation="only_first",
                max_length=self.max_len, padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                prob_matrix = torch.softmax(logits, dim=-1).cpu().numpy()
            for ci in range(len(chunk)):
                res = {}
                for ai, aspect in enumerate(ASPECTS):
                    res[aspect] = self._row_to_result(prob_matrix[ci * n_aspect + ai], aspect)
                out[start + ci] = res
            if progress is not None:
                progress(min(start + chunk_size, n), n)
        return out


# ===========================================================================
# TF-IDF (per-aspek) — best effort
# ===========================================================================
class TfidfAbsaPredictor:
    name_type = "tfidf"

    def __init__(self, model_dir: Path, pattern: str):
        self.models = {}
        self.missing = []
        model_dir = Path(model_dir)
        for aspect in ASPECTS:
            fp = model_dir / pattern.format(aspect=aspect)
            if fp.exists():
                # Model TF-IDF disimpan via joblib.dump (numpy/sparse) — pakai
                # joblib.load; fallback ke pickle untuk format lama.
                try:
                    import joblib
                    self.models[aspect] = joblib.load(fp)
                except Exception:
                    with open(fp, "rb") as f:
                        self.models[aspect] = pickle.load(f)
            else:
                self.missing.append(str(fp))
        if not self.models:
            raise FileNotFoundError(
                "Tidak ada file model TF-IDF yang ditemukan. Dicari:\n  "
                + "\n  ".join(self.missing)
            )

    @staticmethod
    def _unpack(obj):
        """
        Dukung beberapa format serialisasi umum:
          - sklearn Pipeline (vectorizer + clf)  -> langsung predict_proba([text])
          - dict {'vectorizer':.., 'model':..}   -> transform lalu predict_proba
          - dict {'tfidf':.., 'clf':..}
        Sesuaikan blok ini jika format .pkl Anda berbeda.
        """
        if hasattr(obj, "predict_proba") and hasattr(obj, "steps"):
            return ("pipeline", obj)
        if isinstance(obj, dict):
            vec = obj.get("vectorizer") or obj.get("tfidf") or obj.get("vec")
            clf = obj.get("model") or obj.get("clf") or obj.get("classifier")
            if vec is not None and clf is not None:
                return ("split", (vec, clf))
        if hasattr(obj, "predict_proba"):  # estimator telanjang (butuh teks tervektor)
            return ("pipeline", obj)
        raise ValueError("Format .pkl tidak dikenali — sesuaikan TfidfAbsaPredictor._unpack().")

    def predict(self, review_raw: str) -> Dict[str, dict]:
        clean = preprocess(review_raw)
        results = {}
        for aspect in ASPECTS:
            obj = self.models.get(aspect)
            if obj is None:
                results[aspect] = {
                    "sentiment": NONE_LABEL,
                    "confidence": 0.0,
                    "probs": {"positif": 0.0, "netral": 0.0, "negatif": 0.0, NONE_LABEL: 0.0},
                    "task": TASK_TYPE[aspect],
                    "error": "model aspek tidak tersedia",
                }
                continue

            kind, payload = self._unpack(obj)
            if kind == "pipeline":
                proba = payload.predict_proba([clean])[0]
                classes = payload.classes_
            else:
                vec, clf = payload
                X = vec.transform([clean])
                proba = clf.predict_proba(X)[0]
                classes = clf.classes_

            # init keempat kunci (3 sentimen + tidak_disebut/ACD); classes_ TF-IDF
            # berbahasa Inggris -> dinormalisasi ke label app.
            probs = {"positif": 0.0, "netral": 0.0, "negatif": 0.0, NONE_LABEL: 0.0}
            for cls, p in zip(classes, proba):
                probs[_normalise_label(cls)] = float(p)

            task = TASK_TYPE[aspect]
            label, conf = _pick_sentiment(probs, task)
            results[aspect] = {
                "sentiment": label,
                "confidence": conf,
                "probs": probs,
                "task": task,
            }
        return results

    def _proba_to_result(self, proba_row, classes, aspect: str) -> dict:
        """Bangun satu dict aspek dari predict_proba — struktur SAMA predict()."""
        probs = {"positif": 0.0, "netral": 0.0, "negatif": 0.0, NONE_LABEL: 0.0}
        for cls, p in zip(classes, proba_row):
            probs[_normalise_label(cls)] = float(p)
        task = TASK_TYPE[aspect]
        label, conf = _pick_sentiment(probs, task)
        return {"sentiment": label, "confidence": conf, "probs": probs, "task": task}

    def predict_batch(self, reviews, chunk_size: int = 512, progress=None):
        """Inferensi batch (ADITIF). Vectorize seluruh list per aspek (1 predict_proba/aspek).

        Return: list[dict] sepanjang `reviews`, tiap elemen IDENTIK struktur predict().
        `progress(done, total)` opsional dipanggil per aspek.
        """
        cleans = [preprocess(r) for r in reviews]
        n = len(reviews)
        out: list = [dict() for _ in range(n)]
        for ai, aspect in enumerate(ASPECTS):
            obj = self.models.get(aspect)
            if obj is None:
                for i in range(n):
                    out[i][aspect] = {
                        "sentiment": NONE_LABEL, "confidence": 0.0,
                        "probs": {"positif": 0.0, "netral": 0.0, "negatif": 0.0, NONE_LABEL: 0.0},
                        "task": TASK_TYPE[aspect], "error": "model aspek tidak tersedia",
                    }
            else:
                kind, payload = self._unpack(obj)
                if kind == "pipeline":
                    proba = payload.predict_proba(cleans)
                    classes = payload.classes_
                else:
                    vec, clf = payload
                    proba = clf.predict_proba(vec.transform(cleans))
                    classes = clf.classes_
                for i in range(n):
                    out[i][aspect] = self._proba_to_result(proba[i], classes, aspect)
            if progress is not None:
                progress(ai + 1, len(ASPECTS))
        return out


# ===========================================================================
# Factory
# ===========================================================================
def load_predictor(model_name: str):
    from config import MODEL_REGISTRY

    spec = MODEL_REGISTRY[model_name]
    if spec["type"] == "bert":
        return BertAbsaPredictor(spec["path"])
    if spec["type"] == "tfidf":
        return TfidfAbsaPredictor(spec["dir"], spec["pattern"])
    raise ValueError(f"Tipe model tidak dikenali: {spec['type']}")
