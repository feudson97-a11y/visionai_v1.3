#!/bin/bash
# ================================================
# VisionAI — Script d'installation & lancement Mac
# Usage: chmod +x run.sh && ./run.sh
# ================================================

echo ""
echo "╔══════════════════════════════╗"
echo "║   VisionAI — Object Detection ║"
echo "╚══════════════════════════════╝"
echo ""

# Vérifie Python 3
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 non trouvé. Installe-le depuis https://python.org"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1)
echo "✅ $PYTHON_VERSION détecté"

# Détecte puce Apple Silicon ou Intel
ARCH=$(uname -m)
if [ "$ARCH" = "arm64" ]; then
    echo "✅ Apple Silicon (M1/M2/M3) détecté — GPU Metal activé"
else
    echo "✅ Intel Mac détecté"
fi

# Crée l'environnement virtuel si nécessaire
if [ ! -d "venv" ]; then
    echo ""
    echo "📦 Création de l'environnement virtuel..."
    python3 -m venv venv
fi

# Active le venv
source venv/bin/activate
echo "✅ Environnement virtuel activé"

# Installe les dépendances
echo ""
echo "📥 Installation des dépendances..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "🚀 Lancement de VisionAI..."
echo ""
python3 main.py
