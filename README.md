# VisionAI — Guide d'installation macOS

## Structure du projet

```
visionai/
├── main.py          ← Application principale (UI PyQt6)
├── detector.py      ← Moteur de détection YOLOv8
├── styles.py        ← Thème visuel dark mode
├── requirements.txt ← Dépendances Python
├── run.sh           ← Script d'installation & lancement automatique
└── README.md
```

---

## Méthode 1 — Script automatique (recommandé)

Ouvre le **Terminal** sur ton Mac et tape :

```bash
cd ~/Desktop/visionai
chmod +x run.sh
./run.sh
```

Le script installe tout automatiquement et lance l'app. C'est tout !

---

## Méthode 2 — Manuel

### Étape 1 — Ouvre le Terminal
`Cmd + Espace` → tape "Terminal" → Entrée

### Étape 2 — Va dans le dossier du projet
```bash
cd ~/Desktop/visionai
```

### Étape 3 — Crée l'environnement virtuel
```bash
python3 -m venv venv
source venv/bin/activate
```

### Étape 4 — Installe les dépendances
```bash
pip3 install -r requirements.txt
```

### Étape 5 — Lance l'app
```bash
python3 main.py
```

---

## Compatibilité Mac

| Mac | Puce | GPU | Performance |
|-----|------|-----|-------------|
| MacBook M1/M2/M3 | Apple Silicon | Metal (auto) | ⚡ Très rapide |
| MacBook Intel | Intel | CPU | ✅ Correct |
| iMac M-series | Apple Silicon | Metal (auto) | ⚡ Très rapide |
| Mac mini M-series | Apple Silicon | Metal (auto) | ⚡ Très rapide |

---

## Problèmes fréquents sur Mac

### ❌ "python3: command not found"
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python
```

### ❌ "Permission denied: ./run.sh"
```bash
chmod +x run.sh
./run.sh
```

### ❌ La webcam ne s'ouvre pas
Sur macOS, l'accès à la webcam nécessite une autorisation.
Va dans : **Réglages Système → Confidentialité → Caméra** → Active l'accès pour Terminal.

### ❌ PyQt6 ne s'installe pas
```bash
pip3 install --upgrade pip
pip3 install PyQt6 --no-cache-dir
```

### ❌ "xcrun: error" sur Apple Silicon
```bash
xcode-select --install
```

---

## Fonctionnalités

- **Image Upload** — Drag & drop ou bouton Open
- **Live Webcam** — Détection temps réel
- **80 classes COCO** — Personne, voiture, chien, chaise, téléphone...
- **Confidence slider** — Ajuste la sensibilité
- **Bounding boxes** — Couleurs uniques par classe (80 couleurs distinctes)
- **Snapshot** — Sauvegarde la frame annotée
- **Export JSON** — Exporte les détections (label, confidence, bounding box)
- **FPS counter** — Mesure les vraies perfs d'inférence
- **Sélecteur de modèle** — Nano / Small / Medium / Large depuis le header

---

## Corrections v1.1

- ✅ Signal webcam correctement routé (plus de détections sur le mauvais onglet)
- ✅ Race condition sur DetectionThread corrigée (QMutex + flag protecting)
- ✅ `cls_id` casté en `int` explicitement (évite KeyError silencieux)
- ✅ Chargement modèle dans un thread (plus de freeze UI au démarrage)
- ✅ FPS mesuré sur les détections, pas sur les frames webcam
- ✅ Webcam stoppée automatiquement au changement d'onglet
- ✅ Palette 80 couleurs distinctes via HSV (plus de collisions)
- ✅ Export JSON des détections
- ✅ Sélecteur de variante YOLO dans le header
