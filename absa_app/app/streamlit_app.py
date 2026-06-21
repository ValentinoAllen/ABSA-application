"""
Aplikasi web ABSA Ulasan E-Commerce Indonesia.

Jalankan dari ROOT proyek (folder yang berisi `models/`):

    streamlit run app/streamlit_app.py

Fitur:
  - Input ulasan bebas (atau pilih contoh)
  - Pilih model (IndoBERT / IndoBERTweet / TF-IDF+SVM / TF-IDF+LR)
  - Hasil sentimen untuk 5 aspek sekaligus
  - Visualisasi Plotly: confidence per aspek + distribusi probabilitas
  - Pengukuran waktu inferensi (target < 5 detik)
"""
from __future__ import annotations

import io
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# pastikan modul lokal (config, inference, dst.) bisa diimpor saat dijalankan via streamlit
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    ASPECT_DISPLAY,
    ASPECT_ICON,
    ASPECTS,
    DEFAULT_MODEL,
    EXAMPLE_REVIEWS,
    MODEL_REGISTRY,
    SENTIMENT_COLORS,
    SENTIMENT_DISPLAY,
    TASK_TYPE,
)
from inference import load_predictor
from text_preprocessing import preprocess, using_project_pipeline

# ---------------------------------------------------------------------------
# Konfigurasi halaman + sedikit styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ABSA Ulasan E-Commerce Indonesia",
    page_icon="🛍️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 1100px; }
      .aspect-card {
          border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px;
          background: #ffffff; height: 100%;
      }
      .aspect-name { font-weight: 600; font-size: 0.95rem; color: #0f172a; }
      .sent-badge {
          display: inline-block; padding: 3px 12px; border-radius: 999px;
          color: #fff; font-size: 0.8rem; font-weight: 600; margin-top: 6px;
      }
      .conf-text { color: #64748b; font-size: 0.8rem; margin-top: 6px; }
      .task-tag  { color: #94a3b8; font-size: 0.7rem; text-transform: uppercase; letter-spacing: .04em; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loader model (cache supaya hanya dimuat sekali -> inferensi berikutnya cepat)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_predictor(model_name: str):
    return load_predictor(model_name)


# ---------------------------------------------------------------------------
# Komponen visual
# ---------------------------------------------------------------------------
def confidence_chart(results: dict) -> go.Figure:
    aspects, values, colors, labels = [], [], [], []
    for a in ASPECTS:
        r = results[a]
        aspects.append(ASPECT_DISPLAY[a])
        values.append(round(r["confidence"] * 100, 1))
        colors.append(SENTIMENT_COLORS.get(r["sentiment"], "#cbd5e1"))
        labels.append(SENTIMENT_DISPLAY.get(r["sentiment"], r["sentiment"]))

    fig = go.Figure(
        go.Bar(
            x=values,
            y=aspects,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.0f}% · {l}" for v, l in zip(values, labels)],
            textposition="auto",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Tingkat keyakinan model per aspek",
        xaxis=dict(title="Confidence (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def distribution_chart(results: dict) -> go.Figure:
    order = ["positif", "netral", "negatif", "tidak_disebut"]
    fig = go.Figure()
    for sent in order:
        fig.add_trace(
            go.Bar(
                name=SENTIMENT_DISPLAY[sent],
                y=[ASPECT_DISPLAY[a] for a in ASPECTS],
                x=[round(results[a]["probs"].get(sent, 0.0) * 100, 1) for a in ASPECTS],
                orientation="h",
                marker_color=SENTIMENT_COLORS[sent],
                hovertemplate="%{y} · " + SENTIMENT_DISPLAY[sent] + ": %{x:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title="Distribusi probabilitas sentimen",
        barmode="stack",
        xaxis=dict(title="Probabilitas (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_cards(results: dict):
    cols = st.columns(len(ASPECTS))
    for col, a in zip(cols, ASPECTS):
        r = results[a]
        color = SENTIMENT_COLORS.get(r["sentiment"], "#cbd5e1")
        sent_label = SENTIMENT_DISPLAY.get(r["sentiment"], r["sentiment"])
        with col:
            st.markdown(
                f"""
                <div class="aspect-card">
                  <div style="font-size:1.4rem">{ASPECT_ICON[a]}</div>
                  <div class="aspect-name">{ASPECT_DISPLAY[a]}</div>
                  <div class="sent-badge" style="background:{color}">{sent_label}</div>
                  <div class="conf-text">Keyakinan: {r['confidence']*100:.1f}%</div>
                  <div class="task-tag">{r['task']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Helper BATCH
# ---------------------------------------------------------------------------
_LABELS_ORDER = ["positif", "negatif", "netral", "tidak_disebut"]
_TEXTCOL_RE = re.compile(r"review|ulasan|komentar|comment|content|isi", re.IGNORECASE)


def read_csv_robust(uploaded_file) -> pd.DataFrame:
    """Baca CSV tahan-banting: coba beberapa encoding; eksplisit , atau ; sebelum auto-deteksi."""
    raw = uploaded_file.getvalue()
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";", None):
            try:
                kwargs = {"encoding": enc}
                if sep is None:
                    kwargs.update({"sep": None, "engine": "python"})
                else:
                    kwargs["sep"] = sep
                df = pd.read_csv(io.BytesIO(raw), **kwargs)
                if df.shape[1] >= 1:
                    return df
            except Exception as e:  # noqa
                last_err = e
    raise last_err


def guess_text_column(cols) -> str | None:
    for c in cols:
        if _TEXTCOL_RE.search(str(c)):
            return c
    return cols[0] if len(cols) else None


def aggregate_counts(batch_results):
    """counts[aspect][label] dari hasil batch (label di luar 4 kelas -> tidak_disebut)."""
    counts = {a: {l: 0 for l in _LABELS_ORDER} for a in ASPECTS}
    for res in batch_results:
        for a in ASPECTS:
            s = res[a]["sentiment"]
            if s not in counts[a]:
                s = "tidak_disebut"
            counts[a][s] += 1
    return counts


def aggregate_chart(counts, n: int) -> go.Figure:
    """Stacked horizontal bar: % tiap sentimen per aspek di SELURUH ulasan."""
    fig = go.Figure()
    for lbl in _LABELS_ORDER:
        fig.add_trace(go.Bar(
            name=SENTIMENT_DISPLAY[lbl],
            y=[ASPECT_DISPLAY[a] for a in ASPECTS],
            x=[round(counts[a][lbl] / n * 100, 1) for a in ASPECTS],
            orientation="h",
            marker_color=SENTIMENT_COLORS[lbl],
            hovertemplate="%{y} · " + SENTIMENT_DISPLAY[lbl] + ": %{x:.1f}%<extra></extra>",
        ))
    fig.update_layout(
        title=f"Distribusi sentimen per aspek — {n} ulasan",
        barmode="stack",
        xaxis=dict(title="Proporsi ulasan (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=340, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --- ADITIF: agregasi & grafik "kesimpulan" (hanya penyajian) ----------------
# Konvensi: hanya menghitung ulang dari `counts` (hasil batch yang SUDAH dihitung).
# Tidak menyentuh model/inferensi/predict().
_MENTIONED_ORDER = ["positif", "netral", "negatif"]  # tanpa tidak_disebut


def mentioned_breakdown(counts):
    """Komposisi sentimen DI ANTARA ulasan yang MENYEBUT tiap aspek.

    Untuk tiap aspek: EXCLUDE `tidak_disebut`, lalu normalisasi positif/netral/negatif
    ke 100%. Return dict[aspect] -> {"n": int, "pct": {positif/netral/negatif: float}}.
    `n` = jumlah ulasan yang menyebut aspek tsb (positif+netral+negatif).
    """
    out = {}
    for a in ASPECTS:
        n_m = sum(counts[a][lbl] for lbl in _MENTIONED_ORDER)
        if n_m > 0:
            pct = {lbl: counts[a][lbl] / n_m * 100 for lbl in _MENTIONED_ORDER}
        else:
            pct = {lbl: 0.0 for lbl in _MENTIONED_ORDER}
        out[a] = {"n": n_m, "pct": pct}
    return out


def conclusion_chart(breakdown) -> go.Figure | None:
    """Grafik UTAMA: 100% stacked horizontal bar sentimen di antara yang menyebut aspek.

    - Segmen Positif (hijau) / Netral (abu) / Negatif (merah) pakai SENTIMENT_COLORS.
    - Data label eksplisit %positif & %negatif di segmen masing-masing.
    - Label sumbu-y menyertakan n: "Pengiriman (n=284)".
    - Diurutkan dari %negatif TERBESAR -> terkecil (aspek paling bermasalah di atas).
    - Aspek dengan n=0 dilewati. Return None bila tak ada aspek yang disebut.
    """
    items = [(a, breakdown[a]) for a in ASPECTS if breakdown[a]["n"] > 0]
    if not items:
        return None
    items.sort(key=lambda kv: kv[1]["pct"]["negatif"], reverse=True)

    y_labels = [f"{ASPECT_DISPLAY[a]} (n={d['n']})" for a, d in items]
    fig = go.Figure()
    for seg in _MENTIONED_ORDER:
        x_vals = [round(d["pct"][seg], 1) for _, d in items]
        if seg == "positif":
            texts = [f"{v:.0f}% positif" if v > 0 else "" for v in x_vals]
        elif seg == "negatif":
            texts = [f"{v:.0f}% negatif" if v > 0 else "" for v in x_vals]
        else:
            texts = ["" for _ in x_vals]
        fig.add_trace(go.Bar(
            name=SENTIMENT_DISPLAY[seg],
            y=y_labels,
            x=x_vals,
            orientation="h",
            marker_color=SENTIMENT_COLORS[seg],
            text=texts,
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=12),
            cliponaxis=False,
            hovertemplate="%{y} · " + SENTIMENT_DISPLAY[seg] + ": %{x:.1f}%<extra></extra>",
        ))
    fig.update_layout(
        title="Sentimen di antara ulasan yang menyebut aspek (dinormalisasi 100%)",
        barmode="stack",
        xaxis=dict(title="Komposisi sentimen (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=max(240, len(items) * 78),
        margin=dict(l=10, r=10, t=56, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def attention_sentence(breakdown, min_n: int = 20):
    """Pilih aspek dgn %negatif tertinggi yang n-nya memadai (n >= min_n).

    Return (aspect, neg_pct, n) atau None bila tak ada aspek dengan n >= min_n.
    """
    cands = [(a, breakdown[a]) for a in ASPECTS if breakdown[a]["n"] >= min_n]
    if not cands:
        return None
    a, d = max(cands, key=lambda kv: kv[1]["pct"]["negatif"])
    return a, d["pct"]["negatif"], d["n"]


def build_wide_df(reviews, batch_results) -> pd.DataFrame:
    """Format WIDE: 'ulasan' + per aspek label Indonesia + '{aspek}_keyakinan' (3 desimal)."""
    rows = []
    for rv, res in zip(reviews, batch_results):
        row = {"ulasan": rv}
        for a in ASPECTS:
            row[a] = SENTIMENT_DISPLAY.get(res[a]["sentiment"], res[a]["sentiment"])
            row[f"{a}_keyakinan"] = round(float(res[a]["confidence"]), 3)
        rows.append(row)
    cols = ["ulasan"] + [c for a in ASPECTS for c in (a, f"{a}_keyakinan")]
    return pd.DataFrame(rows, columns=cols)


def build_aggregate_df(counts, n: int) -> pd.DataFrame:
    """Ringkasan agregat per aspek: jumlah & % tiap label + mention-rate.

    Kolom LAMA dipertahankan; ditambah kolom DI ANTARA yang menyebut aspek
    (n_mentioned, pct_positif, pct_negatif, pct_netral).
    """
    breakdown = mentioned_breakdown(counts)
    rows = []
    for a in ASPECTS:
        mentioned = n - counts[a]["tidak_disebut"]
        row = {"aspek": a, "n_ulasan": n,
               "mention_rate_%": round(mentioned / n * 100, 1)}
        for lbl in _LABELS_ORDER:
            row[f"{SENTIMENT_DISPLAY[lbl]}_%"] = round(counts[a][lbl] / n * 100, 1)
        # KOLOM BARU: dihitung HANYA dari ulasan yang menyebut aspek tsb
        b = breakdown[a]
        row["n_mentioned"] = b["n"]
        row["pct_positif"] = round(b["pct"]["positif"], 1)
        row["pct_negatif"] = round(b["pct"]["negatif"], 1)
        row["pct_netral"] = round(b["pct"]["netral"], 1)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_name = st.selectbox("Model", list(MODEL_REGISTRY.keys()),
                              index=list(MODEL_REGISTRY.keys()).index(DEFAULT_MODEL))

    use_threshold = st.checkbox(
        "Tandai aspek berkeyakinan rendah sebagai 'tidak yakin'", value=False,
        help="Opsional. Model ACD 4-kelas SUDAH mendeteksi aspek 'tidak disebut' "
             "secara native; heuristik ini hanya override tampilan tambahan untuk "
             "prediksi berkeyakinan rendah.",
    )
    threshold = st.slider("Ambang keyakinan", 0.0, 1.0, 0.55, 0.05,
                          disabled=not use_threshold)

    st.divider()
    st.caption("Pipeline preprocessing: "
               + ("scripts/preprocessing.py (proyek)" if using_project_pipeline()
                  else "fallback bawaan app"))


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🛍️ Analisis Sentimen Berbasis Aspek")
st.markdown(
    "Aspect-Based Sentiment Analysis untuk ulasan produk e-commerce Indonesia. "
    "Model menilai lima aspek — **Kualitas Produk, Harga, Pengiriman, Layanan "
    "Penjual, dan Kemasan** — dan menandai aspek yang tidak disebut. "
    "Gunakan **Analisis Tunggal** untuk satu ulasan atau **Analisis Batch** untuk file CSV."
)

tab_single, tab_batch = st.tabs(["📝 Analisis Tunggal", "📁 Analisis Batch"])

# ===========================================================================
# TAB 1 — ANALISIS TUNGGAL  (UI single-review yang ada, dipindah apa adanya)
# ===========================================================================
with tab_single:
    # state untuk tombol contoh
    if "review_text" not in st.session_state:
        st.session_state.review_text = EXAMPLE_REVIEWS[0]

    st.caption("Contoh ulasan:")
    ex_cols = st.columns(len(EXAMPLE_REVIEWS))
    for i, (c, ex) in enumerate(zip(ex_cols, EXAMPLE_REVIEWS)):
        if c.button(f"Contoh {i+1}", use_container_width=True, help=ex):
            st.session_state.review_text = ex

    review = st.text_area("Teks ulasan", key="review_text", height=120,
                          placeholder="Tulis atau tempel ulasan produk di sini...")

    analyze = st.button("🔍 Analisis", type="primary")

    # --- Eksekusi ---
    if analyze:
        if not review.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
            st.stop()

        try:
            with st.spinner(f"Memuat {model_name}…"):
                predictor = get_predictor(model_name)
        except FileNotFoundError as e:
            st.error(str(e))
            st.info("Model berbasis BERT memerlukan checkpoint di folder `models/…`. "
                    "Pastikan Anda menjalankan app dari root proyek.")
            st.stop()
        except Exception as e:  # noqa
            st.error(f"Gagal memuat model: {e}")
            st.stop()

        t0 = time.perf_counter()
        results = predictor.predict(review)
        elapsed = time.perf_counter() - t0

        # heuristik threshold (opsional, hanya tampilan)
        if use_threshold:
            for a in ASPECTS:
                if results[a]["confidence"] < threshold:
                    results[a]["sentiment"] = "tidak_disebutkan"

        # label-source warning untuk BERT
        src = getattr(predictor, "label_source", None)
        if src and "fallback" in src:
            st.warning("Urutan label sentimen memakai fallback di config.py. "
                       "Verifikasi `SENTIMENT_FALLBACK_ID2LABEL` agar sesuai training.")

        # --- ringkasan ---
        pos = sum(1 for a in ASPECTS if results[a]["sentiment"] == "positif")
        neg = sum(1 for a in ASPECTS if results[a]["sentiment"] == "negatif")
        net = sum(1 for a in ASPECTS if results[a]["sentiment"] == "netral")
        nm = sum(1 for a in ASPECTS if results[a]["sentiment"] == "tidak_disebut")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Aspek positif", pos)
        m2.metric("Aspek negatif", neg)
        m3.metric("Aspek netral", net)
        m4.metric("Tidak disebut", nm)
        m5.metric("Waktu inferensi", f"{elapsed:.2f}s",
                  delta="di bawah target 5s" if elapsed < 5 else "melebihi 5s",
                  delta_color="normal" if elapsed < 5 else "inverse")

        st.subheader("Hasil per aspek")
        render_cards(results)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(confidence_chart(results), use_container_width=True)
        with c2:
            st.plotly_chart(distribution_chart(results), use_container_width=True)

        with st.expander("Lihat teks setelah preprocessing"):
            st.code(preprocess(review) or "(kosong setelah preprocessing)", language="text")

        st.caption(
            "Catatan metodologis: model ACD 4-kelas mendeteksi apakah tiap aspek "
            "**disebut** di ulasan — aspek yang tidak disebut ditandai *Tidak disebut*, "
            "bukan dipaksa berlabel sentimen. Aspek bertanda *binary* (Pengiriman, "
            "Layanan Penjual, Kemasan) tetap tanpa kelas netral sesuai Strategi Evaluasi "
            "Adaptif (Opsi B), namun kelas *Tidak disebut* tetap dipertahankan."
        )
    else:
        st.info("Pilih atau tulis ulasan, lalu klik **Analisis**.")


# ===========================================================================
# TAB 2 — ANALISIS BATCH (baru)
# ===========================================================================
with tab_batch:
    st.subheader("Analisis banyak ulasan dari file CSV")
    st.caption("🔒 Semua proses berjalan LOKAL di mesin ini — tidak ada data ulasan "
               "yang dikirim ke server/internet mana pun.")

    # template
    _tmpl = pd.DataFrame({"ulasan": [EXAMPLE_REVIEWS[0], EXAMPLE_REVIEWS[2]]})
    st.download_button("⬇️ Unduh template CSV (1 kolom 'ulasan')",
                       _tmpl.to_csv(index=False).encode("utf-8-sig"),
                       file_name="template_ulasan.csv", mime="text/csv")

    up = st.file_uploader("Unggah CSV ulasan", type="csv")
    if up is None:
        st.info("Unggah CSV berisi kolom ulasan untuk memulai analisis batch.")
    else:
        try:
            df_in = read_csv_robust(up)
        except Exception as e:  # noqa
            st.error(f"Gagal membaca CSV: {e}")
            st.stop()
        if df_in is None or df_in.empty or len(df_in.columns) == 0:
            st.error("CSV kosong atau tidak ada kolom yang terbaca.")
            st.stop()

        st.write(f"Pratinjau data ({len(df_in)} baris, {len(df_in.columns)} kolom):")
        st.dataframe(df_in.head(), use_container_width=True)

        cols = list(df_in.columns)
        default_col = guess_text_column(cols)
        text_col = st.selectbox(
            "Kolom teks ulasan", cols,
            index=cols.index(default_col) if default_col in cols else 0,
            help="Otomatis memilih kolom yang namanya cocok review/ulasan/komentar/comment/content/isi.")

        n_rows = len(df_in)
        if n_rows > 2000:
            st.warning(f"File besar ({n_rows} baris). Proses bisa beberapa menit "
                       "(dijalankan per chunk). Anda tetap bisa melanjutkan.")

        if st.button("🚀 Analisis Batch", type="primary"):
            try:
                with st.spinner(f"Memuat {model_name}…"):
                    predictor = get_predictor(model_name)
            except Exception as e:  # noqa
                st.error(f"Gagal memuat model: {e}")
                st.stop()

            # buang baris kosong/NaN SETELAH preprocessing (preprocessing proyek yg sama)
            series = df_in[text_col]
            kept = []
            for idx in range(n_rows):
                val = series.iloc[idx]
                if pd.isna(val):
                    continue
                if not preprocess(str(val)).strip():
                    continue
                kept.append(str(val))
            skipped = n_rows - len(kept)
            if skipped:
                st.info(f"{skipped} baris dilewati (kosong/NaN setelah preprocessing).")
            if not kept:
                st.error("Tidak ada ulasan valid untuk dianalisis.")
                st.stop()

            # inferensi BATCHED + progress per chunk
            bar = st.progress(0.0, text="Memproses…")

            def _prog(done, total):
                bar.progress(min(done / total, 1.0), text=f"Memproses… {done}/{total}")

            t0 = time.perf_counter()
            batch_results = predictor.predict_batch(kept, progress=_prog)
            elapsed = time.perf_counter() - t0
            bar.progress(1.0, text="Selesai")

            n = len(batch_results)
            counts = aggregate_counts(batch_results)
            st.success(f"Selesai: {n} ulasan dianalisis dalam {elapsed:.1f}s ({model_name}).")

            # (a) GRAFIK KESIMPULAN — sentimen di antara yang MENYEBUT aspek (UTAMA)
            breakdown = mentioned_breakdown(counts)
            st.subheader("Sentimen di antara ulasan yang menyebut aspek")

            # kalimat kesimpulan otomatis (di ATAS grafik)
            att = attention_sentence(breakdown, min_n=20)
            if att is not None:
                a_att, neg_att, n_att = att
                st.warning(
                    f"⚠️ Area paling perlu perhatian: **{ASPECT_DISPLAY[a_att]}** — "
                    f"{neg_att:.0f}% dari {n_att} ulasan yang menyebutnya bersentimen negatif."
                )
            elif any(breakdown[a]["n"] > 0 for a in ASPECTS):
                st.info("ℹ️ Belum ada aspek dengan jumlah penyebutan memadai (n ≥ 20); "
                        "kesimpulan per aspek belum bisa ditarik karena datanya terlalu sedikit.")
            else:
                st.info("ℹ️ Tidak ada ulasan yang menyebut aspek apa pun pada batch ini.")

            fig_concl = conclusion_chart(breakdown)
            if fig_concl is not None:
                st.plotly_chart(fig_concl, use_container_width=True)
            st.caption("Dihitung HANYA dari ulasan yang menyebut tiap aspek "
                       "(*Tidak disebut* dikecualikan), lalu dinormalisasi ke 100%. "
                       "Aspek diurutkan dari %negatif terbesar.")
            empty_aspects = [ASPECT_DISPLAY[a] for a in ASPECTS if breakdown[a]["n"] == 0]
            if empty_aspects:
                st.caption("Tidak ada ulasan menyebut aspek ini: " + ", ".join(empty_aspects) + ".")

            # (b) KONTEKS SEKUNDER — cakupan / distribusi penuh (termasuk tidak_disebut)
            st.divider()
            st.subheader("Cakupan: seberapa sering tiap aspek dibahas")
            st.plotly_chart(aggregate_chart(counts, n), use_container_width=True)
            st.caption("Mention-rate per aspek (% ulasan yang menyebut aspek tsb):")
            mcols = st.columns(len(ASPECTS))
            for col, a in zip(mcols, ASPECTS):
                mentioned = n - counts[a]["tidak_disebut"]
                col.metric(ASPECT_DISPLAY[a], f"{mentioned / n * 100:.0f}%")

            # (b) TABEL per-ulasan (wide)
            wide = build_wide_df(kept, batch_results)
            st.subheader("Hasil per ulasan")
            st.dataframe(wide, use_container_width=True, height=360)

            # (c) DOWNLOAD
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_model = re.sub(r"[^0-9A-Za-z]+", "_", model_name).strip("_")
            d1, d2 = st.columns(2)
            d1.download_button(
                "⬇️ Unduh hasil per-ulasan (CSV wide)",
                wide.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"absa_batch_{safe_model}_{ts}.csv", mime="text/csv",
                use_container_width=True)
            d2.download_button(
                "⬇️ Unduh ringkasan agregat (CSV)",
                build_aggregate_df(counts, n).to_csv(index=False).encode("utf-8-sig"),
                file_name=f"absa_ringkasan_{safe_model}_{ts}.csv", mime="text/csv",
                use_container_width=True)
            st.caption("Kolom *_keyakinan* (0–1, 3 desimal) disertakan agar baris "
                       "berkeyakinan rendah bisa Anda filter. Ringkasan agregat kini "
                       "memuat kolom *n_mentioned, pct_positif, pct_negatif, pct_netral* "
                       "(dihitung di antara ulasan yang menyebut aspek). Proses 100% lokal.")
