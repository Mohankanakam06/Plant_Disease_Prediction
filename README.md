# 🌿 Plant Disease Prediction

A deep learning powered app that identifies **38 types of plant diseases** from leaf images. Upload a photo of a plant leaf and get an instant diagnosis with confidence score.

![Python](https://img.shields.io/badge/Python-3.9--3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange)
![Gradio](https://img.shields.io/badge/Gradio-4.36-green)

## Supported Plants

Apple · Blueberry · Cherry · Corn · Grape · Orange · Peach · Pepper · Potato · Raspberry · Soybean · Squash · Strawberry · Tomato

---

## Quick Start (Windows)

### 1. Download or Clone

```powershell
git clone https://github.com/<your-username>/Plant_Disease_Prediction.git
cd Plant_Disease_Prediction
```

Or click **Code → Download ZIP** on GitHub, extract, and open the folder.

### 2. Create Virtual Environment & Install

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

### 3. Run the App

```powershell
python app_gradio.py
```

Open **http://127.0.0.1:7860** in your browser. Upload a leaf image and click **Analyze**.

### One-Click (after setup)

Double-click `run_app.bat` to launch the app.

---

## Quick Start (macOS / Linux)

```bash
git clone https://github.com/<your-username>/Plant_Disease_Prediction.git
cd Plant_Disease_Prediction
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python app_gradio.py
```

---

## Project Structure

```
Plant_Disease_Prediction/
├── app_gradio.py          # Main Gradio app (run this)
├── trained_model.h5       # Pre-trained CNN model
├── trained_model.keras    # Model in Keras format
├── training_hist.json     # Training history / metrics
├── home_page.jpeg         # Home page image asset
├── requirements.txt       # Python dependencies (pinned)
├── run_app.bat            # Windows one-click launcher
├── README.md              # This file
└── .gitignore
```

## Requirements

- **Python 3.9 – 3.12** (64-bit recommended)
- ~1.5 GB disk space for dependencies
- No GPU required (runs on CPU)

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Make sure the virtual environment is activated (`.venv\Scripts\activate`) |
| Model loading warnings | Harmless — the `.h5` model loads fine as a fallback |
| Port 7860 in use | Close other Gradio apps, or change the port in code |
| Slow first start | TensorFlow initialization takes 15–30s on first run — normal |

## License

This project is for educational purposes.
