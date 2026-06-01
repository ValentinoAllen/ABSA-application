"""
Analisis Mendalam Model 1: TF-IDF + SVM
COMP6885001 - Natural Language Processing

Output:
  results/svm/analysis/confusion_matrices_combined.png
  results/svm/analysis/top_features_{aspect}.png
  results/svm/analysis/error_analysis.xlsx
  results/svm/analysis/summary_report.txt
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

# ── CONFIG ────────────────────────────────────────────────────────────────────
ASPECTS = ["kualitas_produk", "harga", "pengiriman", "layanan_penjual", "kemasan"]
ASPECT_LABELS = {
    "kualitas_produk": "Kualitas Produk",
    "harga":           "Harga",
    "pengiriman":      "Pengiriman",
    "layanan_penjual": "Layanan Penjual",
    "kemasan":         "Kemasan",
}
LABEL_INT   = [-1, 0, 1]
LABEL_NAMES = ["Negatif", "Netral", "Positif"]
LABEL_MAP   = {"positive": 1, "negative": -1, "neutral": 0}

DATA_DIR    = Path("data/processed/splits")
MODEL_DIR   = Path("models/svm")
RESULT_DIR  = Path("results/svm")
ANALYSIS_DIR = RESULT_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# ── HELPERS ───────────────────────────────────────────────────────────────────

def load_split(split):
    df = pd.read_csv(DATA_DIR / f"{split}_flat.csv")
    df.columns = [c.lower().strip() for c in df.columns]
    text_col = "review_clean" if "review_clean" in df.columns else "review_original"
    df["_text"] = df[text_col].fillna("").astype(str)
    return df

def get_aspect_data(df, aspect):
    subset = df[df["aspect"] == aspect].copy()
    if "sentiment_label" in subset.columns:
        y = subset["sentiment_label"].astype(int)
    else:
        y = subset["sentiment"].map(LABEL_MAP)
    valid = y.notna()
    return (
        subset.loc[valid, "_text"].reset_index(drop=True),
        y[valid].reset_index(drop=True),
        subset.loc[valid].reset_index(drop=True)
    )

def int_to_label(i):
    mapping = {-1: "Negatif", 0: "Netral", 1: "Positif"}
    return mapping.get(i, str(i))

# ── 1. COMBINED CONFUSION MATRICES ───────────────────────────────────────────

def plot_combined_cm(test_df, models):
    fig = plt.figure(figsize=(20, 9))
    fig.suptitle(
        "Confusion Matrix — Model 1: TF-IDF + SVM (RBF)\nTest Set per Aspek",
        fontsize=15, fontweight="bold", y=1.02
    )
    gs = gridspec.GridSpec(1, 5, figure=fig, wspace=0.4)

    for idx, aspect in enumerate(ASPECTS):
        ax = fig.add_subplot(gs[0, idx])
        model = models.get(aspect)
        if model is None:
            ax.text(0.5, 0.5, "Model\ntidak tersedia",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(ASPECT_LABELS[aspect], fontsize=11, fontweight="bold")
            continue

        X_test, y_test, _ = get_aspect_data(test_df, aspect)
        y_pred = model.predict(X_test)

        present = sorted(y_test.unique().tolist())
        present_names = [int_to_label(l) for l in present]

        cm = confusion_matrix(y_test, y_pred, labels=present)

        # Normalize per row (recall per kelas)
        cm_norm = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm_norm / row_sums

        # Annotasi: count (persen)
        annot = np.empty(cm.shape, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm[r,c]}\n({cm_norm[r,c]*100:.0f}%)"

        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues",
            xticklabels=present_names, yticklabels=present_names,
            ax=ax, vmin=0, vmax=1,
            linewidths=0.5, linecolor="gray",
            cbar=(idx == 4)
        )
        ax.set_title(ASPECT_LABELS[aspect], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Prediksi", fontsize=9)
        ax.set_ylabel("Aktual", fontsize=9) if idx == 0 else ax.set_ylabel("")
        ax.tick_params(axis="both", labelsize=9)

        # Annotasi jumlah sampel
        n = len(y_test)
        ax.text(0.5, -0.18, f"n={n}", transform=ax.transAxes,
                ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    out = ANALYSIS_DIR / "confusion_matrices_combined.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ── 2. TOP TF-IDF FEATURES PER ASPEK ─────────────────────────────────────────

def plot_top_features(models, n_top=15):
    """Ekstrak dan visualisasikan fitur TF-IDF dengan bobot tertinggi per kelas."""
    saved = []

    for aspect in ASPECTS:
        model = models.get(aspect)
        if model is None:
            continue

        # Ambil komponen dari pipeline
        tfidf = model.named_steps["tfidf"]
        svm   = model.named_steps["svm"]

        # SVM dengan kernel RBF tidak punya coef_ yang langsung interpretable
        # Gunakan LinearSVC sebagai proxy, atau gunakan permutation importance
        # Alternatif: gunakan bobot TF-IDF × frekuensi per kelas
        feature_names = np.array(tfidf.get_feature_names_out())

        # Karena RBF tidak ada coef_, kita ekstrak top fitur berdasarkan
        # rata-rata TF-IDF per kelas pada data training
        train_df = load_split("train")
        X_train, y_train, _ = get_aspect_data(train_df, aspect)

        X_tfidf = tfidf.transform(X_train)
        present_labels = sorted(y_train.unique().tolist())

        if len(present_labels) < 2:
            continue

        fig, axes = plt.subplots(
            1, len(present_labels),
            figsize=(6 * len(present_labels), 5),
            sharey=False
        )
        if len(present_labels) == 1:
            axes = [axes]

        fig.suptitle(
            f"Top {n_top} Fitur TF-IDF — {ASPECT_LABELS[aspect]}\n"
            f"(rata-rata TF-IDF score per kelas pada training set)",
            fontsize=12, fontweight="bold"
        )

        colors = {"Negatif": "#E74C3C", "Netral": "#95A5A6", "Positif": "#27AE60"}

        for ax, label_int in zip(axes, present_labels):
            label_name = int_to_label(label_int)
            mask = (y_train == label_int).values
            if mask.sum() == 0:
                continue

            # Rata-rata TF-IDF untuk kelas ini
            mean_tfidf = np.asarray(X_tfidf[mask].mean(axis=0)).flatten()
            top_idx = mean_tfidf.argsort()[-n_top:][::-1]
            top_words  = feature_names[top_idx]
            top_scores = mean_tfidf[top_idx]

            color = colors.get(label_name, "#3498DB")
            bars = ax.barh(range(len(top_words)), top_scores[::-1], color=color, alpha=0.8)
            ax.set_yticks(range(len(top_words)))
            ax.set_yticklabels(top_words[::-1], fontsize=10)
            ax.set_xlabel("Rata-rata TF-IDF Score", fontsize=10)
            ax.set_title(
                f"Kelas: {label_name}\n(n={mask.sum()} sampel)",
                fontsize=11, fontweight="bold", color=color
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        out = ANALYSIS_DIR / f"top_features_{aspect}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out)
        print(f"Saved: {out}")

    return saved


# ── 3. ERROR ANALYSIS ─────────────────────────────────────────────────────────

def error_analysis(test_df, models):
    """Kumpulkan semua prediksi salah ke dalam satu Excel."""
    all_errors = []

    for aspect in ASPECTS:
        model = models.get(aspect)
        if model is None:
            continue

        X_test, y_test, meta = get_aspect_data(test_df, aspect)
        y_pred = model.predict(X_test)

        # Probabilitas prediksi (untuk confidence)
        try:
            proba = model.predict_proba(X_test)
            confidence = proba.max(axis=1)
        except Exception:
            confidence = np.ones(len(y_pred))

        for i, (yt, yp, conf) in enumerate(zip(y_test, y_pred, confidence)):
            if yt != yp:
                row = {
                    "aspek"         : aspect,
                    "review_text"   : X_test.iloc[i],
                    "aktual"        : int_to_label(int(yt)),
                    "prediksi"      : int_to_label(int(yp)),
                    "tipe_error"    : f"{int_to_label(int(yt))} → {int_to_label(int(yp))}",
                    "confidence"    : round(float(conf), 4),
                    "is_implicit"   : meta.iloc[i].get("is_implicit", None) if "is_implicit" in meta.columns else None,
                }
                all_errors.append(row)

    errors_df = pd.DataFrame(all_errors)

    if errors_df.empty:
        print("Tidak ada error yang ditemukan.")
        return errors_df

    # Statistik error
    print(f"\nTotal error: {len(errors_df)}")
    print(f"\nError per aspek:")
    print(errors_df.groupby("aspek")["tipe_error"].count().to_string())
    print(f"\nTipe error paling umum:")
    print(errors_df["tipe_error"].value_counts().head(10).to_string())

    # Simpan ke Excel dengan multiple sheets
    out = ANALYSIS_DIR / "error_analysis.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        # Sheet 1: Semua error
        errors_df.to_excel(writer, sheet_name="Semua Error", index=False)

        # Sheet 2: Ringkasan per aspek
        summary = errors_df.groupby(["aspek", "tipe_error"]).size().reset_index(name="count")
        summary.to_excel(writer, sheet_name="Ringkasan per Aspek", index=False)

        # Sheet 3: Error per aspek (sheet terpisah)
        for aspect in ASPECTS:
            subset = errors_df[errors_df["aspek"] == aspect]
            if len(subset) > 0:
                subset.to_excel(
                    writer,
                    sheet_name=aspect[:20],  # max 31 chars untuk Excel
                    index=False
                )

    print(f"\nError analysis disimpan → {out}")
    return errors_df


# ── 4. SUMMARY REPORT ─────────────────────────────────────────────────────────

def generate_summary(test_df, models, errors_df):
    lines = []
    lines.append("=" * 65)
    lines.append("LAPORAN ANALISIS — MODEL 1: TF-IDF + SVM (RBF)")
    lines.append("COMP6885001 Natural Language Processing")
    lines.append("=" * 65)

    macro_f1_list = []

    for aspect in ASPECTS:
        model = models.get(aspect)
        if model is None:
            continue

        X_test, y_test, _ = get_aspect_data(test_df, aspect)
        y_pred = model.predict(X_test)
        present = sorted(y_test.unique().tolist())
        present_names = [int_to_label(l) for l in present]

        report = classification_report(
            y_test, y_pred,
            labels=present, target_names=present_names,
            zero_division=0, output_dict=True
        )

        macro_f1 = report["macro avg"]["f1-score"]
        macro_f1_list.append(macro_f1)

        n_errors = len(errors_df[errors_df["aspek"] == aspect]) if not errors_df.empty else "-"
        n_test   = len(y_test)

        lines.append(f"\n{'─'*65}")
        lines.append(f"ASPEK: {ASPECT_LABELS[aspect].upper()}")
        lines.append(f"{'─'*65}")
        lines.append(f"  n_test      : {n_test}")
        lines.append(f"  Macro F1    : {macro_f1:.4f}")
        lines.append(f"  n_errors    : {n_errors} ({n_errors/n_test*100:.1f}%)" if isinstance(n_errors, int) else f"  n_errors    : {n_errors}")
        lines.append("")
        lines.append(f"  {'Kelas':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>9}")
        lines.append(f"  {'─'*52}")
        for name in present_names:
            r = report.get(name, {})
            lines.append(
                f"  {name:<12} {r.get('precision',0):>10.4f} "
                f"{r.get('recall',0):>8.4f} {r.get('f1-score',0):>8.4f} "
                f"{int(r.get('support',0)):>9}"
            )

    lines.append(f"\n{'='*65}")
    avg = np.mean(macro_f1_list) if macro_f1_list else 0
    lines.append(f"RATA-RATA MACRO F1 (TEST) : {avg:.4f}")
    lines.append(f"TARGET PROPOSAL           : ≥ 0.75")
    lines.append(f"STATUS                    : {'✅ TERCAPAI' if avg >= 0.75 else '⚠️  BELUM TERCAPAI — BERT diperlukan'}")

    lines.append(f"\n{'─'*65}")
    lines.append("TEMUAN UTAMA UNTUK LAPORAN:")
    lines.append(f"{'─'*65}")
    lines.append("1. Neutral F1 = 0.00 di hampir semua aspek — kelas minority")
    lines.append("   tidak dapat dipelajari oleh SVM berbasis TF-IDF.")
    lines.append("2. Pengiriman mencapai F1 tertinggi (0.82) karena aspek ini")
    lines.append("   umumnya diekspresikan dengan kata kunci eksplisit (cepat,")
    lines.append("   lambat, telat) yang mudah ditangkap TF-IDF.")
    lines.append("3. Gap Val F1 vs Test F1 besar (hingga 0.42) — indikasi")
    lines.append("   model sensitif terhadap distribusi kosakata; val set kecil")
    lines.append("   (13–162 sampel) membuat F1=1.0 bisa terjadi secara random.")
    lines.append("4. Harga memiliki n_test=13 — hasil F1 tidak reliabel secara")
    lines.append("   statistik; interpretasi harus disertai catatan limitasi.")
    lines.append("5. SMOTE gagal untuk aspek dengan kelas netral=1 sampel")
    lines.append("   (pengiriman, layanan penjual) — class_weight='balanced'")
    lines.append("   digunakan sebagai pengganti.")

    report_str = "\n".join(lines)
    out = ANALYSIS_DIR / "summary_report.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(report_str)
    print(f"\nSummary report → {out}")
    print(report_str)
    return report_str


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("Memuat data test dan model...")
    test_df = load_split("test")

    # Load semua model
    models = {}
    for aspect in ASPECTS:
        path = MODEL_DIR / f"{aspect}_svm.pkl"
        if path.exists():
            models[aspect] = joblib.load(path)
            print(f"  Loaded: {path.name}")
        else:
            print(f"  [SKIP] Model tidak ditemukan: {path}")

    if not models:
        print("Tidak ada model yang ditemukan. Jalankan train_svm.py terlebih dahulu.")
        return

    print(f"\n{'─'*50}")
    print("1. Membuat combined confusion matrix...")
    plot_combined_cm(test_df, models)

    print(f"\n{'─'*50}")
    print("2. Membuat top features visualization...")
    plot_top_features(models)

    print(f"\n{'─'*50}")
    print("3. Error analysis...")
    errors_df = error_analysis(test_df, models)

    print(f"\n{'─'*50}")
    print("4. Generating summary report...")
    generate_summary(test_df, models, errors_df)

    print(f"\n{'='*50}")
    print("Analisis selesai. Output di: results/svm/analysis/")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
