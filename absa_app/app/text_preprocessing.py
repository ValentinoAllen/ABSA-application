"""
Pipeline preprocessing teks untuk inferensi.

Mereplikasi tahapan di `scripts/preprocessing.py` (lihat Subbab 3.2 laporan):
  1. lowercasing
  2. ekstraksi emoji  -> token teks (mis. 😊 -> "smiling face")
  3. hapus URL / mention / hashtag
  4. hapus karakter non-alfanumerik
  5. reduksi karakter berulang (bagusss -> baguss)
  6. normalisasi slang (IndoCollex + kosakata e-commerce)

PENTING untuk reproduktibilitas:
  Demi akurasi maksimal, preprocessing saat inferensi sebaiknya IDENTIK dengan
  saat training. Cara paling aman: impor fungsi asli dari scripts/preprocessing.py.
  App ini otomatis mencoba mengimpornya; jika gagal, fallback ke implementasi di
  bawah (yang dibuat semirip mungkin dengan deskripsi pipeline pada laporan).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

try:
    import emoji as _emoji
    _HAS_EMOJI = True
except ImportError:  # pragma: no cover
    _HAS_EMOJI = False

# ---------------------------------------------------------------------------
# (Opsional) coba pakai preprocessing asli milik proyek
# ---------------------------------------------------------------------------
_PROJECT_PREPROCESS = None
try:  # pragma: no cover - tergantung lingkungan lokal
    import sys
    from config import PROJECT_ROOT  # type: ignore
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    # Ganti nama fungsi di bawah jika di scripts/preprocessing.py namanya berbeda.
    from preprocessing import preprocess_text as _PROJECT_PREPROCESS  # type: ignore
except Exception:
    _PROJECT_PREPROCESS = None


# ---------------------------------------------------------------------------
# Kamus slang
# ---------------------------------------------------------------------------
DEFAULT_SLANG: Dict[str, str] = {
    "mantul": "bagus",
    "mantap": "bagus",
    "mantab": "bagus",
    "kerenn": "keren",
    "recommended": "direkomendasikan",
    "recomended": "direkomendasikan",
    "seller": "penjual",
    "buyer": "pembeli",
    "ongkir": "ongkos kirim",
    "gpp": "tidak apa apa",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "bngt": "banget",
    "sdh": "sudah",
    "udh": "sudah",
    "dgn": "dengan",
    "yg": "yang",
    "tp": "tapi",
    "krn": "karena",
    "jd": "jadi",
    "dpt": "dapat",
    "okeh": "oke",
    "thanks": "terima kasih",
    "thx": "terima kasih",
    "fast": "cepat",
    "respon": "respons",
    "packing": "pengemasan",
    "real": "asli",
    "ori": "asli",
    "kw": "tiruan",
}


@lru_cache(maxsize=1)
def load_slang_dict(path: Optional[str] = None) -> Dict[str, str]:
    """Muat kamus slang dari JSON jika ada, gabungkan dengan default."""
    merged = dict(DEFAULT_SLANG)
    try:
        from config import SLANG_DICT_PATH  # type: ignore
        p = Path(path) if path else SLANG_DICT_PATH
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                user = json.load(f)
            if isinstance(user, dict):
                merged.update({str(k).lower(): str(v).lower() for k, v in user.items()})
    except Exception:
        pass
    return merged


# ---------------------------------------------------------------------------
# Langkah-langkah
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_WS_RE = re.compile(r"\s+")


def _extract_emoji(text: str) -> str:
    """Konversi emoji -> token teks bahasa Inggris (😊 -> ' smiling face ')."""
    if not _HAS_EMOJI:
        # Tanpa library emoji: buang karakter non-ASCII agar tidak mengganggu.
        return text.encode("ascii", "ignore").decode("ascii")
    demojized = _emoji.demojize(text, delimiters=(" ", " "), language="en")
    return demojized.replace("_", " ")


def _fallback_preprocess(text: str, slang: Dict[str, str]) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()                       # 1. lowercase
    text = _extract_emoji(text)               # 2. emoji -> token
    text = _URL_RE.sub(" ", text)             # 3. URL
    text = _MENTION_RE.sub(" ", text)         #    mention
    text = _HASHTAG_RE.sub(" ", text)         #    hashtag
    text = _NON_ALNUM_RE.sub(" ", text)       # 4. non-alfanumerik
    text = _REPEAT_RE.sub(r"\1\1", text)      # 5. reduksi karakter berulang
    # 6. normalisasi slang (per token)
    tokens = [slang.get(tok, tok) for tok in text.split()]
    text = " ".join(tokens)
    text = _WS_RE.sub(" ", text).strip()      # rapikan spasi
    return text


def preprocess(text: str) -> str:
    """Entry point tunggal. Pakai preprocessing proyek jika tersedia."""
    if _PROJECT_PREPROCESS is not None:  # pragma: no cover
        try:
            return _PROJECT_PREPROCESS(text)
        except Exception:
            pass
    return _fallback_preprocess(text, load_slang_dict())


def using_project_pipeline() -> bool:
    """True jika berhasil memakai scripts/preprocessing.py asli."""
    return _PROJECT_PREPROCESS is not None
