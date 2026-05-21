# ☁️ Cloud-based Healthcare Resource Management System

> **SCLA – 1st | ITM Universe, Gwalior | IEEE Format | March 2026**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)](https://flask.palletsprojects.com)
[![Sklearn](https://img.shields.io/badge/Scikit--Learn-1.5-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📄 About

Practical implementation of the IEEE research paper:

**"Cloud-based Healthcare Resource Management Systems"**

Live disease prediction model (41 diseases, 132 symptoms) served via a Flask REST API, with a research paper showcase website.

---

## 🗂️ Structure

```
chrms/
├── model/
│   ├── train.py            ← Train the ML model
│   ├── predict.py          ← CLI prediction tool
│   └── symptoms_list.json  ← Generated after training
│
├── api/
│   ├── app.py              ← Flask REST API
│   ├── requirements.txt    ← Dependencies
│   └── test_api.py         ← Test all endpoints
│
├── web/
│   └── index.html          ← Research paper website + AI demo
│
└── README.md
```

---

## ⚡ Quick Start (3 Steps)

### Step 1 — Install dependencies
```bash
pip install -r api/requirements.txt
```

### Step 2 — Train the model
```bash
python model/train.py
```
Output: `model/disease_model.pkl`, `model/label_encoder.pkl`, `model/symptoms_list.json`

### Step 3 — Run the API
```bash
python api/app.py
```
API live at → `http://localhost:5000`

### Step 4 — Open website
Open `web/index.html` in browser. (Works offline too with fallback mode)

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| GET | `/symptoms` | List all 132 symptoms |
| GET | `/diseases` | List all 41 diseases |
| POST | `/predict` | Predict disease from symptoms |

### Example — Predict
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["fever", "cough", "fatigue", "breathlessness"]}'
```

```json
{
  "predicted_disease": "Pneumonia",
  "confidence": 0.91,
  "top_3_predictions": [
    {"disease": "Pneumonia",       "probability": 0.91},
    {"disease": "Bronchial Asthma","probability": 0.05},
    {"disease": "Tuberculosis",    "probability": 0.04}
  ],
  "matched_symptoms": ["fever", "cough", "fatigue", "breathlessness"],
  "unrecognized_symptoms": []
}
```

---

## 🧠 ML Model Details

| Item | Detail |
|------|--------|
| Algorithm | Random Forest Classifier |
| Trees | 200 |
| Features | 132 binary symptom flags |
| Classes | 41 diseases |
| Accuracy | ~98% |
| Framework | scikit-learn |

---

## ☁️ Deploy to Render (Free)

1. Push to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Root directory: `api/`
4. Start command: `python app.py`
5. Done ✅

---

## 👨‍💻 Author

**Harsh Singh Tomar** — B.Tech CSE, ITM Universe, Gwalior  
Full Stack Developer | MERN | ML

- 🌐 [quietflow.vercel.app](https://quietflow.vercel.app)
- 🌐 [tolko.onrender.com](https://tolko.onrender.com)

---

## 📜 License

MIT License
