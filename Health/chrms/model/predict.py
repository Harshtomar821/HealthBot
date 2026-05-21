"""
predict.py - Standalone Disease Prediction Utility
====================================================
Usage: python model/predict.py
"""

import os
import json
import pickle
import numpy as np

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

def load_artifacts():
    model_path = os.path.join(MODEL_DIR, "disease_model.pkl")
    le_path    = os.path.join(MODEL_DIR, "label_encoder.pkl")
    symp_path  = os.path.join(MODEL_DIR, "symptoms_list.json")

    if not all(os.path.exists(p) for p in [model_path, le_path, symp_path]):
        print("❌ Model not found. Run: python model/train.py first.")
        exit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    with open(symp_path) as f:
        symptoms_list = json.load(f)

    return model, le, symptoms_list


ALIASES = {
    "fever":       "high_fever",
    "rash":        "skin_rash",
    "vomit":       "vomiting",
    "tired":       "fatigue",
    "dizzy":       "dizziness",
    "coughing":    "cough",
    "breathless":  "breathlessness",
    "headaches":   "headache",
    "nauseous":    "nausea",
    "stomach ache":"stomach_pain",
    "belly pain":  "abdominal_pain",
}

def predict(symptoms_input, model, le, symptoms_list):
    """
    symptoms_input: list of symptom strings e.g. ["fever", "cough"]
    Returns: dict with predicted disease and top-3 probabilities
    """
    # Normalize input + apply aliases
    normalized = []
    for s in symptoms_input:
        clean = s.strip().lower().replace(" ", "_")
        clean = ALIASES.get(clean, clean)
        normalized.append(clean)

    # Build feature vector
    feature_vector = np.array(
        [1 if s in normalized else 0 for s in symptoms_list]
    ).reshape(1, -1)

    # Predict
    proba = model.predict_proba(feature_vector)[0]
    top3_idx = np.argsort(proba)[::-1][:3]

    result = {
        "predicted_disease": le.classes_[top3_idx[0]],
        "confidence": round(float(proba[top3_idx[0]]), 4),
        "top_3": [
            {
                "disease": le.classes_[i],
                "probability": round(float(proba[i]), 4)
            }
            for i in top3_idx
        ],
        "matched_symptoms": [s for s in normalized if s in symptoms_list],
        "unrecognized_symptoms": [s for s in normalized if s not in symptoms_list]
    }
    return result


if __name__ == "__main__":
    model, le, symptoms_list = load_artifacts()

    print("\n🏥 CHRMS — Disease Prediction CLI")
    print("   Type symptoms separated by commas. Type 'quit' to exit.\n")
    print(f"   Available symptoms ({len(symptoms_list)} total).")
    print("   Example: fever, cough, fatigue, breathlessness\n")

    while True:
        user_input = input("Enter symptoms: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        symptoms = [s.strip() for s in user_input.split(",")]
        result = predict(symptoms, model, le, symptoms_list)

        print(f"\n  🔬 Predicted Disease : {result['predicted_disease']}")
        print(f"  📊 Confidence        : {result['confidence'] * 100:.1f}%")
        print(f"  📋 Top 3 Predictions :")
        for i, p in enumerate(result["top_3"], 1):
            bar = "█" * int(p["probability"] * 30)
            print(f"      {i}. {p['disease']:<35} {bar} {p['probability']*100:.1f}%")
        if result["unrecognized_symptoms"]:
            print(f"  ⚠️  Unrecognized     : {result['unrecognized_symptoms']}")
        print()
