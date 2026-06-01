"""
ABSA Annotation Tool v3 — Shopee Indonesia
Kategori: Elektronik · Fashion · Rumah Tangga

Run: streamlit run annotation_tool.py
"""

import streamlit as st
import pandas as pd
import os
from datetime import datetime

ASPECTS = {
    "kualitas_produk": "📦 Kualitas Produk",
    "harga": "💰 Harga",
    "pengiriman": "🚚 Pengiriman",
    "layanan_penjual": "🛒 Layanan Penjual",
    "kemasan": "📬 Kemasan",
}

SENTIMENT_OPTIONS = ["none", "positive", "negative", "neutral"]
SENTIMENT_LABELS = {
    "none": "⬜ Tidak Disebut",
    "positive": "✅ Positif",
    "negative": "❌ Negatif",
    "neutral": "➖ Netral",
}

PRODUCT_CATEGORIES = ["elektronik", "fashion", "rumah_tangga"]
CAT_CONFIG = {
    "elektronik": {
        "label": "💻 Elektronik",
        "color": "#1e3a5f", "text": "#60a5fa", "border": "#1d4ed8",
        "hint": "HP, laptop, audio, kamera, aksesori gadget, dll.",
    },
    "fashion": {
        "label": "👗 Fashion",
        "color": "#3b1f4e", "text": "#c084fc", "border": "#7e22ce",
        "hint": "Pakaian, sepatu, tas, aksesoris, jam tangan, dll.",
    },
    "rumah_tangga": {
        "label": "🏠 Rumah Tangga",
        "color": "#1c2a1e", "text": "#4ade80", "border": "#166534",
        "hint": "Peralatan dapur, furnitur, dekorasi, peralatan mandi, dll.",
    },
}

DEFAULT_DATA_PATH = "data/annotated/to_annotate.xlsx"
SAVE_PATH = "data/annotated/annotated_results.xlsx"

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ABSA Annotation Tool",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background-color: #0f1117; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #1a1d27; border-right: 1px solid #2d3148; }
    .review-card {
        background: linear-gradient(135deg, #1e2235 0%, #171b2e 100%);
        border: 1px solid #2d3148; border-radius: 16px;
        padding: 28px 32px; margin-bottom: 16px;
        line-height: 1.9; color: #e8ecf4;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }
    .review-meta { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #6b7280; margin-bottom: 12px; }
    .aspect-header { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #7c85a2; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 4px; margin-top: 14px; }
    .implicit-box { background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 6px 10px; margin-top: 4px; }
    .stat-box { background: #1e2235; border: 1px solid #2d3148; border-radius: 12px; padding: 14px; text-align: center; margin-bottom: 8px; }
    .stat-number { font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem; font-weight: 600; color: #818cf8; }
    .stat-label { font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 4px; }
    h1 { font-family: 'IBM Plex Sans', sans-serif !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }
    hr { border-color: #2d3148 !important; }
    .cat-box { border-radius: 10px; padding: 10px 14px; margin-bottom: 6px; font-size: 0.82rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# STATE & DATA
# ─────────────────────────────────────────────
def init_state():
    for k, v in {"current_idx": 0, "df": None}.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


def load_data(path):
    df = pd.read_excel(path)
    for aspect in ASPECTS:
        if aspect not in df.columns:
            df[aspect] = "none"
        else:
            df[aspect] = df[aspect].fillna("none").astype(str)
        impl_col = f"{aspect}_implicit"
        if impl_col not in df.columns:
            df[impl_col] = False
        else:
            df[impl_col] = df[impl_col].fillna(False)
    if "product_category" not in df.columns:
        df["product_category"] = "elektronik"
    else:
        df["product_category"] = df["product_category"].fillna("elektronik").astype(str)
        df["product_category"] = df["product_category"].apply(
            lambda x: x if x in PRODUCT_CATEGORIES else "elektronik"
        )
    if "annotated" not in df.columns:
        df["annotated"] = False
    if "annotated_at" not in df.columns:
        df["annotated_at"] = ""
    df["annotated_at"] = df["annotated_at"].astype(str).replace({"nan": "", "None": ""})
    if "notes" not in df.columns:
        df["notes"] = ""
    df["notes"] = df["notes"].astype(str).replace({"nan": "", "None": ""})
    return df


def save_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_excel(path, index=False)


def detect_review_col(df):
    for c in ["review", "ulasan", "text", "content", "komentar", "Review",
              "review_text", "Customer Review"]:
        if c in df.columns:
            return c
    str_cols = df.select_dtypes(include="object").columns.tolist()
    if str_cols:
        avg = {c: df[c].dropna().astype(str).str.len().mean() for c in str_cols}
        return max(avg, key=avg.get)
    return df.columns[0]


def detect_rating_col(df):
    for c in ["rating", "bintang", "score", "stars", "Customer Rating"]:
        if c in df.columns:
            return c
    return None


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏷️ ABSA Tool")
    st.markdown('<div style="font-family:IBM Plex Mono;font-size:0.65rem;color:#4b5563;letter-spacing:0.1em">SHOPEE INDONESIA · COMP6885001</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### 📂 Dataset")
    uploaded = st.file_uploader("Upload Excel", type=["xlsx"])
    if uploaded:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
            tmp.write(uploaded.read())
        st.session_state.df = load_data(tmp.name)
        st.session_state.current_idx = 0
        st.success(f"Loaded {len(st.session_state.df)} rows")
    elif st.session_state.df is None:
        for path in [SAVE_PATH, DEFAULT_DATA_PATH]:
            if os.path.exists(path):
                st.session_state.df = load_data(path)
                st.info(f"Loaded: {path}")
                break

    if st.session_state.df is not None:
        df = st.session_state.df
        total = len(df)
        done = int(df["annotated"].sum())
        pct = done / total if total > 0 else 0

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{done}</div><div class="stat-label">Selesai</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{total-done}</div><div class="stat-label">Tersisa</div></div>', unsafe_allow_html=True)
        st.progress(pct)
        st.markdown(f'<div style="font-family:IBM Plex Mono;font-size:0.7rem;color:#6b7280;text-align:center">{pct*100:.1f}% selesai</div>', unsafe_allow_html=True)

        # Per-category progress
        st.divider()
        st.markdown("### 🗂️ Per Kategori")
        ann_df = df[df["annotated"] == True]
        for cat in PRODUCT_CATEGORIES:
            cfg = CAT_CONFIG[cat]
            n_done = len(ann_df[ann_df["product_category"] == cat])
            n_total = len(df[df["product_category"] == cat])
            pct_cat = n_done / n_total if n_total > 0 else 0
            st.markdown(f"""
            <div class="cat-box" style="background:{cfg['color']};border:1px solid {cfg['border']}">
                <span style="color:{cfg['text']};font-weight:600">{cfg['label']}</span>
                <span style="color:#94a3b8;font-family:IBM Plex Mono;font-size:0.7rem;float:right">{n_done}/{n_total}</span>
                <div style="background:#0f1117;border-radius:4px;height:4px;margin-top:6px">
                    <div style="background:{cfg['border']};width:{pct_cat*100:.0f}%;height:4px;border-radius:4px"></div>
                </div>
            </div>""", unsafe_allow_html=True)

        # Implicit stats
        st.divider()
        st.markdown("### 🔍 Aspek Implisit")
        if len(ann_df) > 0:
            for ak, al in ASPECTS.items():
                impl_col = f"{ak}_implicit"
                mentioned = ann_df[ann_df[ak] != "none"]
                n_impl = int(mentioned[impl_col].sum()) if impl_col in ann_df.columns and len(mentioned) > 0 else 0
                n_total_m = len(mentioned)
                st.markdown(f'<div style="font-size:0.72rem;color:#94a3b8;margin-bottom:2px">{al}: <span style="font-family:IBM Plex Mono;color:#6366f1">{n_impl}/{n_total_m}</span> implisit</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown("### 🧭 Navigasi")
        jump = st.number_input("Lompat ke baris #", min_value=1, max_value=total,
                                value=st.session_state.current_idx + 1, step=1)
        if st.button("Pergi", use_container_width=True):
            st.session_state.current_idx = int(jump) - 1
        if st.button("⏭️ Belum selesai", use_container_width=True):
            pending = df[df["annotated"] == False].index.tolist()
            if pending:
                st.session_state.current_idx = pending[0]
                st.rerun()

        st.divider()
        st.markdown("### 💾 Export")
        if st.button("💾 Simpan", use_container_width=True, type="primary"):
            save_data(st.session_state.df, SAVE_PATH)
            st.success("Tersimpan!")
        import io
        buf = io.BytesIO()
        st.session_state.df.to_excel(buf, index=False)
        buf.seek(0)
        st.download_button(
            "⬇️ Download Excel", data=buf,
            file_name=f"annotated_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
st.markdown("# 🏷️ ABSA Annotation Tool")
st.markdown('<div style="font-family:IBM Plex Mono;font-size:0.7rem;color:#4b5563;margin-bottom:20px">COMP6885001 · NLP FINAL PROJECT · SHOPEE INDONESIA</div>', unsafe_allow_html=True)

if st.session_state.df is None:
    st.markdown("""
    <div style="background:#1e2235;border:1px dashed #2d3148;border-radius:16px;padding:48px;text-align:center;">
        <div style="font-size:3rem;margin-bottom:16px">📂</div>
        <div style="color:#94a3b8">Upload file Excel di sidebar, atau taruh <code>to_annotate.xlsx</code> di <code>data/annotated/</code></div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

df = st.session_state.df
total = len(df)
idx = st.session_state.current_idx
review_col = detect_review_col(df)
rating_col = detect_rating_col(df)
row = df.iloc[idx]

# ── Review card ──────────────────────────────
is_done = bool(row.get("annotated", False))
status_badge = (
    '<span style="background:#052e16;color:#4ade80;border:1px solid #166534;border-radius:5px;padding:2px 8px;font-size:0.7rem;font-family:IBM Plex Mono">✓ selesai</span>'
    if is_done else
    '<span style="background:#1c1917;color:#78716c;border:1px solid #44403c;border-radius:5px;padding:2px 8px;font-size:0.7rem;font-family:IBM Plex Mono">belum</span>'
)

rating_html = ""
if rating_col and pd.notna(row.get(rating_col)):
    try:
        rv = int(row[rating_col])
        rating_html = f'<span style="background:#1e2235;border:1px solid #374151;border-radius:5px;padding:2px 10px;font-family:IBM Plex Mono;font-size:0.8rem;color:#fbbf24;margin-left:6px">{"⭐"*rv} {rv}/5</span>'
    except Exception:
        pass

cat_val = str(row.get("product_category", "elektronik"))
if cat_val not in CAT_CONFIG:
    cat_val = "elektronik"
cfg = CAT_CONFIG[cat_val]
cat_badge = f'<span style="background:{cfg["color"]};color:{cfg["text"]};border:1px solid {cfg["border"]};border-radius:5px;padding:2px 10px;font-size:0.7rem;font-family:IBM Plex Mono;font-weight:600;margin-left:6px">{cfg["label"]}</span>'

st.markdown(f"""
<div class="review-card">
    <div class="review-meta">BARIS #{idx+1}/{total} &nbsp;·&nbsp; {status_badge}{rating_html}{cat_badge}</div>
    <div style="font-size:1.08rem;color:#cbd5e1;line-height:1.9">{str(row[review_col])}</div>
</div>
""", unsafe_allow_html=True)

# ── 1. Kategori Produk ───────────────────────
st.markdown("### 🗂️ Kategori Produk")
st.markdown('<div style="font-size:0.82rem;color:#64748b;margin-bottom:10px">Pilih kategori produk yang diulas — untuk analisis cross-domain robustness.</div>', unsafe_allow_html=True)

cat_cols = st.columns(3)
for i, cat in enumerate(PRODUCT_CATEGORIES):
    cfg_c = CAT_CONFIG[cat]
    with cat_cols[i]:
        st.markdown(f'<div style="font-size:0.72rem;color:{cfg_c["text"]};font-family:IBM Plex Mono;margin-bottom:4px">{cfg_c["hint"]}</div>', unsafe_allow_html=True)

current_cat = str(row.get("product_category", "elektronik"))
if current_cat not in PRODUCT_CATEGORIES:
    current_cat = "elektronik"

selected_cat = st.radio(
    "Kategori",
    options=PRODUCT_CATEGORIES,
    format_func=lambda x: CAT_CONFIG[x]["label"],
    index=PRODUCT_CATEGORIES.index(current_cat),
    horizontal=True,
    label_visibility="collapsed",
    key=f"cat_{idx}",
)

st.divider()

# ── 2. Label Aspek + Implicit ────────────────
st.markdown("### 🏷️ Label Aspek-Sentimen")
st.markdown("""
<div style="font-size:0.82rem;color:#64748b;margin-bottom:14px">
    Pilih sentimen per aspek. Centang <strong>🔍 Implisit</strong> jika aspek 
    <em>tidak disebutkan langsung</em> — misalnya <em>"pesen kemarin nyampe pagi ini"</em> 
    adalah implisit Pengiriman karena kata "pengiriman" tidak muncul.
</div>
""", unsafe_allow_html=True)

current_labels = {}
current_implicits = {}
cols = st.columns(len(ASPECTS))

for i, (aspect_key, aspect_label) in enumerate(ASPECTS.items()):
    with cols[i]:
        current_val = str(row.get(aspect_key, "none"))
        if current_val not in SENTIMENT_OPTIONS:
            current_val = "none"

        st.markdown(f'<div class="aspect-header">{aspect_label}</div>', unsafe_allow_html=True)
        selected_sentiment = st.radio(
            label=aspect_label,
            options=SENTIMENT_OPTIONS,
            format_func=lambda x: SENTIMENT_LABELS[x],
            index=SENTIMENT_OPTIONS.index(current_val),
            key=f"sent_{idx}_{aspect_key}",
            label_visibility="collapsed",
        )
        current_labels[aspect_key] = selected_sentiment

        impl_col = f"{aspect_key}_implicit"
        current_impl = bool(row.get(impl_col, False))

        if selected_sentiment != "none":
            st.markdown('<div class="implicit-box">', unsafe_allow_html=True)
            is_implicit = st.checkbox(
                "🔍 Implisit",
                value=current_impl,
                key=f"impl_{idx}_{aspect_key}",
                help=f"Centang jika '{aspect_label.split(' ',1)[1]}' tidak disebutkan langsung dalam teks",
            )
            st.markdown('</div>', unsafe_allow_html=True)
            current_implicits[impl_col] = is_implicit
        else:
            current_implicits[impl_col] = False

# ── Notes ────────────────────────────────────
st.markdown('<div style="font-family:IBM Plex Mono;font-size:0.72rem;color:#7c85a2;letter-spacing:0.1em;text-transform:uppercase;margin-top:14px;margin-bottom:6px">📝 Catatan (opsional)</div>', unsafe_allow_html=True)
notes_val = str(row.get("notes", ""))
if notes_val in ("nan", "None"):
    notes_val = ""
notes = st.text_area("Catatan", value=notes_val,
                      placeholder="Tulis catatan jika ada ambiguitas atau kasus edge...",
                      label_visibility="collapsed", height=68)

st.divider()

# ── Actions ──────────────────────────────────
col_prev, col_save, col_next, col_skip = st.columns([1, 2, 1, 1])

with col_prev:
    if st.button("← Prev", use_container_width=True, disabled=(idx == 0)):
        st.session_state.current_idx -= 1
        st.rerun()

with col_save:
    if st.button("✅ Simpan & Lanjut", use_container_width=True, type="primary"):
        for ak, val in current_labels.items():
            st.session_state.df.at[idx, ak] = val
        for ic, val in current_implicits.items():
            if ic not in st.session_state.df.columns:
                st.session_state.df[ic] = False
            st.session_state.df.at[idx, ic] = val
        st.session_state.df.at[idx, "product_category"] = selected_cat
        st.session_state.df["notes"] = st.session_state.df["notes"].astype(str)
        st.session_state.df.at[idx, "notes"] = str(notes) if notes else ""
        st.session_state.df["annotated_at"] = st.session_state.df["annotated_at"].astype(str)
        st.session_state.df.at[idx, "annotated_at"] = datetime.now().isoformat()
        st.session_state.df.at[idx, "annotated"] = True
        save_data(st.session_state.df, SAVE_PATH)
        if idx < total - 1:
            st.session_state.current_idx += 1
        st.rerun()

with col_next:
    if st.button("Next →", use_container_width=True, disabled=(idx == total - 1)):
        st.session_state.current_idx += 1
        st.rerun()

with col_skip:
    if st.button("⏭ Skip", use_container_width=True):
        if idx < total - 1:
            st.session_state.current_idx += 1
            st.rerun()

st.markdown('<div style="text-align:center;margin-top:8px;font-family:IBM Plex Mono;font-size:0.65rem;color:#374151">💡 Checkbox "Implisit" hanya muncul saat aspek dipilih selain "Tidak Disebut"</div>', unsafe_allow_html=True)