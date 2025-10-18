#!/bin/bash

# Script d'installation AeroPredict Pro pour MacBook Pro Intel
# Couleurs pour l'output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}🚀 Installation AeroPredict Pro - Maintenance Prédictive IA${NC}"
echo "=================================================="

# 1. Création de la structure
echo -e "${GREEN}📁 Création de la structure du projet...${NC}"
mkdir -p AeroPredict-Pro/{data/{raw,processed},models/saved,src}
cd AeroPredict-Pro

# 2. Création environnement virtuel
echo -e "${GREEN}🐍 Configuration Python 3.11...${NC}"
python3.11 -m venv venv
source venv/bin/activate

# 3. Mise à jour pip
pip install --upgrade pip

# 4. Installation des packages essentiels (version optimisée pour Intel Mac)
echo -e "${GREEN}📦 Installation des packages ML...${NC}"
pip install --no-cache-dir \
    numpy==1.24.3 \
    pandas==2.0.3 \
    scikit-learn==1.3.0 \
    tensorflow-macos==2.13.0 \
    xgboost==1.7.6 \
    lightgbm==4.0.0

echo -e "${GREEN}📊 Installation des packages de visualisation...${NC}"
pip install --no-cache-dir \
    matplotlib==3.7.2 \
    seaborn==0.12.2 \
    plotly==5.15.0 \
    streamlit==1.28.0

echo -e "${GREEN}🔧 Installation des outils supplémentaires...${NC}"
pip install --no-cache-dir \
    joblib==1.3.1 \
    tqdm==4.65.0 \
    shap==0.42.1 \
    imbalanced-learn==0.11.0

# 5. Téléchargement du dataset NASA
echo -e "${GREEN}📥 Téléchargement du dataset NASA C-MAPSS...${NC}"
mkdir -p data/raw
cd data/raw

# Téléchargement depuis le miroir NASA
curl -L "https://ti.arc.nasa.gov/c/6/" -o cmapss.zip 2>/dev/null || \
wget "https://raw.githubusercontent.com/hankehly/nasa-cmaps/master/data/train_FD001.txt" || \
curl -o train_FD001.txt "https://raw.githubusercontent.com/hankehly/nasa-cmaps/master/data/train_FD001.txt"

cd ../..

# 6. Création du fichier requirements.txt
echo -e "${GREEN}📝 Génération requirements.txt...${NC}"
pip freeze > requirements.txt

# 7. Message de succès
echo ""
echo -e "${GREEN}✅ Installation terminée avec succès !${NC}"
echo "=================================================="
echo "Pour lancer le projet :"
echo "1. source venv/bin/activate"
echo "2. streamlit run app.py"
echo ""
echo "Dataset NASA disponible dans : data/raw/"
echo "=================================================="
