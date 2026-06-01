#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# setup_mac.sh — One-time setup script untuk ABSA Annotation Tool
# Jalankan SEKALI saat pertama kali setup di Mac baru
# Usage: bash setup_mac.sh
# ─────────────────────────────────────────────────────────────────

set -e  # exit on error

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║   ABSA Shopee · Mac Setup Script             ║"
echo "║   COMP6885001 · Binus University             ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# ── Check Python ──────────────────────────────
echo "🔍 Checking Python..."
if ! command -v python3 &>/dev/null; then
    echo "❌ Python3 not found. Install via: brew install python@3.11"
    exit 1
fi
PYTHON_VERSION=$(python3 --version 2>&1)
echo "✅ Found: $PYTHON_VERSION"

# ── Create project structure ──────────────────
echo ""
echo "📁 Creating project structure..."
mkdir -p data/{raw,processed,annotated}
mkdir -p notebooks
mkdir -p src/{preprocessing,models,evaluation}
mkdir -p outputs/{figures,reports}
mkdir -p scripts
echo "✅ Folders created"

# ── Virtual environment ───────────────────────
echo ""
echo "🐍 Setting up virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "✅ .venv created"
else
    echo "ℹ️  .venv already exists, skipping"
fi

source .venv/bin/activate
echo "✅ Virtual environment activated"

# ── Install dependencies ──────────────────────
echo ""
echo "📦 Installing dependencies..."
pip install --upgrade pip --quiet
pip install \
    kaggle \
    pandas \
    numpy \
    openpyxl \
    datasets \
    tqdm \
    scikit-learn \
    transformers \
    torch \
    streamlit \
    matplotlib \
    seaborn \
    jupyter \
    ipykernel \
    --quiet

echo "✅ Dependencies installed"

# ── Save requirements.txt ─────────────────────
pip freeze > requirements.txt
echo "✅ requirements.txt saved"

# ── Kaggle setup check ────────────────────────
echo ""
echo "🔑 Checking Kaggle API..."
if [ -f ~/.kaggle/kaggle.json ]; then
    chmod 600 ~/.kaggle/kaggle.json
    echo "✅ kaggle.json found and permissions set"
else
    echo "⚠️  ~/.kaggle/kaggle.json not found"
    echo "   → Login ke kaggle.com → Account → API → Create New Token"
    echo "   → Download kaggle.json lalu jalankan:"
    echo "   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
fi

# ── Create .gitignore ─────────────────────────
echo ""
echo "📝 Creating .gitignore..."
cat > .gitignore << 'EOF'
# Virtual environment
.venv/

# Data files (too large for git)
data/raw/
data/processed/*.csv
data/processed/*.json

# Secrets
.env
kaggle.json
*.json

# Python cache
__pycache__/
*.pyc
*.pyo
.ipynb_checkpoints/
*.egg-info/
dist/
build/

# OS
.DS_Store
Thumbs.db

# Models (too large)
models/
*.bin
*.pt
*.pth
*.safetensors
EOF
echo "✅ .gitignore created"

# ── Create README ─────────────────────────────
if [ ! -f README.md ]; then
cat > README.md << 'EOF'
# ABSA Shopee Indonesia

**Aspect-Based Sentiment Analysis untuk Ulasan Produk E-Commerce Indonesia**

| | |
|---|---|
| **Course** | COMP6885001 — Natural Language Processing |
| **University** | Binus University, Alam Sutera |
| **Team** | Valentino Allen Prasetyo & Michael Hendrilie |

## Target Aspek
| Aspek | Kode |
|-------|------|
| Kualitas Produk | `kualitas_produk` |
| Harga | `harga` |
| Pengiriman | `pengiriman` |
| Layanan Penjual | `layanan_penjual` |
| Kemasan | `kemasan` |

## Quick Start

```bash
# Aktifkan virtual environment
source .venv/bin/activate

# Jalankan annotation tool
streamlit run annotation_tool.py

# Jalankan Jupyter Notebook
jupyter notebook
```

## Project Phases
- [x] Fase 1: Data Collection & Annotation Prep
- [ ] Fase 2: Manual Annotation (1.500 samples)
- [ ] Fase 3: Model Training & Evaluation
- [ ] Fase 4: Deployment (Streamlit)

## Struktur Folder
```
absa-shopee/
├── data/
│   ├── raw/            ← dataset mentah dari Kaggle
│   ├── processed/      ← full_dataset.csv
│   └── annotated/      ← to_annotate.xlsx, hasil anotasi
├── notebooks/          ← eksplorasi & analisis
├── src/
│   ├── preprocessing/
│   ├── models/
│   └── evaluation/
├── outputs/
│   ├── figures/
│   └── reports/
├── scripts/            ← utilitas (data collection, dll)
├── annotation_tool.py  ← Streamlit annotation interface
└── requirements.txt
```
EOF
echo "✅ README.md created"
fi

# ── Done ──────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║   ✅ Setup selesai!                           ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
echo "Langkah selanjutnya:"
echo ""
echo "  1. Aktifkan venv setiap buka terminal:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Taruh to_annotate.xlsx di:"
echo "     data/annotated/to_annotate.xlsx"
echo ""
echo "  3. Jalankan annotation tool:"
echo "     streamlit run annotation_tool.py"
echo ""
