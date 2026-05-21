"""
app.py - Flask REST API for Disease Prediction
================================================
Paper: Cloud-based Healthcare Resource Management Systems
Section V: Real-time Decision Support

Run: python api/app.py
API: http://localhost:5000
"""

import os
import sys
import json
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Path setup so model/ is importable ──────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, "model")
sys.path.insert(0, BASE_DIR)

app = Flask(__name__)
CORS(app)  # Allow web/index.html to call the API

# ── Load artifacts at startup ────────────────────────────────────────────────
def load_model():
    model_path = os.path.join(MODEL_DIR, "disease_model.pkl")
    le_path    = os.path.join(MODEL_DIR, "label_encoder.pkl")
    symp_path  = os.path.join(MODEL_DIR, "symptoms_list.json")

    missing = [p for p in [model_path, le_path, symp_path] if not os.path.exists(p)]
    if missing:
        print("\n❌ Missing model files. Run: python model/train.py\n")
        return None, None, None

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    with open(symp_path) as f:
        symptoms_list = json.load(f)

    print(f"✅ Model loaded | {len(symptoms_list)} symptoms | {len(le.classes_)} diseases")
    return model, le, symptoms_list


MODEL, LE, SYMPTOMS_LIST = load_model()


# ── Helper ───────────────────────────────────────────────────────────────────
ALIASES = {
    "fever":        "high_fever",
    "rash":         "skin_rash",
    "vomit":        "vomiting",
    "tired":        "fatigue",
    "dizzy":        "dizziness",
    "coughing":     "cough",
    "breathless":   "breathlessness",
    "headaches":    "headache",
    "nauseous":     "nausea",
}

def make_prediction(symptoms_input):
    normalized = []
    for s in symptoms_input:
        clean = s.strip().lower().replace(" ", "_")
        clean = ALIASES.get(clean, clean)
        normalized.append(clean)
    feature_vector = np.array(
        [1 if s in normalized else 0 for s in SYMPTOMS_LIST]
    ).reshape(1, -1)

    proba   = MODEL.predict_proba(feature_vector)[0]
    top3    = np.argsort(proba)[::-1][:3]

    return {
        "predicted_disease": LE.classes_[top3[0]],
        "confidence": round(float(proba[top3[0]]), 4),
        "top_3_predictions": [
            {"disease": LE.classes_[i], "probability": round(float(proba[i]), 4)}
            for i in top3
        ],
        "matched_symptoms": [s for s in normalized if s in SYMPTOMS_LIST],
        "unrecognized_symptoms": [s for s in normalized if s not in SYMPTOMS_LIST],
    }


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "project": "Cloud-based Healthcare Resource Management System",
        "paper":   "SCLA-1st | ITM Universe, Gwalior | 2026",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict":  "Predict disease from symptoms",
            "GET /symptoms":  "List all valid symptoms",
            "GET /diseases":  "List all predictable diseases",
            "GET /health":    "Health check",
        }
    })


@app.route("/health", methods=["GET"])
def health():
    status = "ok" if MODEL is not None else "model_not_loaded"
    return jsonify({
        "status": status,
        "model_loaded": MODEL is not None,
        "symptoms_count": len(SYMPTOMS_LIST) if SYMPTOMS_LIST else 0,
        "diseases_count": len(LE.classes_) if LE is not None else 0,
    })


@app.route("/symptoms", methods=["GET"])
def get_symptoms():
    if not SYMPTOMS_LIST:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({
        "symptoms": SYMPTOMS_LIST,
        "total": len(SYMPTOMS_LIST)
    })


@app.route("/diseases", methods=["GET"])
def get_diseases():
    if LE is None:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({
        "diseases": list(LE.classes_),
        "total": len(LE.classes_)
    })


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Run: python model/train.py"}), 503

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Send JSON body: {\"symptoms\": [\"fever\", \"cough\"]}"}), 400

    symptoms = data.get("symptoms", [])
    if not symptoms or not isinstance(symptoms, list):
        return jsonify({"error": "\"symptoms\" must be a non-empty list of strings"}), 400
    if len(symptoms) > 50:
        return jsonify({"error": "Too many symptoms. Max 50 allowed."}), 400

    result = make_prediction(symptoms)
    return jsonify(result)


# ── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  CHRMS Flask API")
    print("  http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
