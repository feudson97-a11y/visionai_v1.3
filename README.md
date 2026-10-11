# VisionAI — macOS Installation Guide

## Project structure

```
visionai/
├── main.py          ← Main application (PyQt6 UI)
├── detector.py      ← YOLOv8 detection engine
├── styles.py        ← Dark mode visual theme
├── requirements.txt ← Python dependencies
├── run.sh           ← Automatic install & launch script
└── README.md
```

---

## Option 1 — Automatic script (recommended)

Open **Terminal** on your Mac and run:

```bash
cd ~/Desktop/visionai
chmod +x run.sh
./run.sh
```

The script installs everything automatically and launches the app. That's it!

---

## Option 2 — Manual

### Step 1 — Open Terminal
`Cmd + Space` → type "Terminal" → Enter

### Step 2 — Go to the project folder
```bash
cd ~/Desktop/visionai
```

### Step 3 — Create the virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4 — Install the dependencies
```bash
pip3 install -r requirements.txt
```

### Step 5 — Launch the app
```bash
python3 main.py
```

---

## Mac compatibility

| Mac | Chip | GPU | Performance |
|-----|------|-----|-------------|
| MacBook M1/M2/M3 | Apple Silicon | Metal (auto) | ⚡ Very fast |
| MacBook Intel | Intel | CPU | ✅ Good |
| iMac M-series | Apple Silicon | Metal (auto) | ⚡ Very fast |
| Mac mini M-series | Apple Silicon | Metal (auto) | ⚡ Very fast |

---

## Common issues on Mac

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

### ❌ The webcam does not open
On macOS, webcam access requires permission.
Go to: **System Settings → Privacy & Security → Camera** → allow access for Terminal.

### ❌ PyQt6 fails to install
```bash
pip3 install --upgrade pip
pip3 install PyQt6 --no-cache-dir
```

### ❌ "xcrun: error" on Apple Silicon
```bash
xcode-select --install
```

---

## Features

- **Image Upload** — Drag & drop or the Open button
- **Live Webcam** — Real-time detection
- **80 COCO classes** — Person, car, dog, chair, phone...
- **Confidence slider** — Adjust the sensitivity
- **Bounding boxes** — A unique color per class (80 distinct colors)
- **Snapshot** — Save the annotated frame
- **JSON export** — Export detections (label, confidence, bounding box)
- **FPS counter** — Measures real inference performance
- **Model selector** — Nano / Small / Medium / Large from the header

---

## v1.1 fixes

- ✅ Webcam signal routed correctly (no more detections on the wrong tab)
- ✅ Race condition in DetectionThread fixed (QMutex + protecting flag)
- ✅ `cls_id` explicitly cast to `int` (prevents a silent KeyError)
- ✅ Model loaded in a background thread (no more UI freeze at startup)
- ✅ FPS measured on detections, not on webcam frames
- ✅ Webcam stopped automatically when switching tabs
- ✅ 80-color distinct palette via HSV (no more collisions)
- ✅ JSON export of detections
- ✅ YOLO variant selector in the header
