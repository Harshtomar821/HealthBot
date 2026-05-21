"""
train.py - Disease Prediction Model
====================================
Paper: Cloud-based Healthcare Resource Management Systems
Section IV-B: AI and Machine Learning

Run: python model/train.py
Output: disease_model.pkl, label_encoder.pkl, symptoms_list.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Synthetic dataset (no internet needed) ──────────────────────────────────
DISEASES = {
    "Fungal infection":    ["itching","skin_rash","nodal_skin_eruptions","dischromic_patches"],
    "Allergy":             ["continuous_sneezing","shivering","chills","watering_from_eyes"],
    "GERD":                ["stomach_pain","acidity","ulcers_on_tongue","vomiting","cough"],
    "Chronic cholestasis": ["itching","vomiting","yellowish_skin","nausea","loss_of_appetite"],
    "Drug Reaction":       ["itching","skin_rash","stomach_pain","burning_micturition"],
    "Peptic ulcer disease":["vomiting","loss_of_appetite","abdominal_pain","passage_of_gases"],
    "AIDS":                ["muscle_wasting","patches_in_throat","high_fever","extra_marital_contacts"],
    "Diabetes":            ["fatigue","weight_loss","restlessness","lethargy","irregular_sugar_level"],
    "Gastroenteritis":     ["vomiting","sunken_eyes","dehydration","diarrhoea"],
    "Bronchial Asthma":    ["fatigue","cough","high_fever","breathlessness","family_history"],
    "Hypertension":        ["headache","chest_pain","dizziness","loss_of_balance","lack_of_concentration"],
    "Migraine":            ["acidity","indigestion","headache","blurred_and_distorted_vision","stiff_neck"],
    "Cervical spondylosis":["back_pain","weakness_in_limbs","neck_pain","dizziness","loss_of_balance"],
    "Paralysis":           ["vomiting","headache","weakness_of_one_body_side","altered_sensorium"],
    "Jaundice":            ["itching","vomiting","fatigue","weight_loss","high_fever","yellowish_skin"],
    "Malaria":             ["chills","vomiting","high_fever","sweating","headache","nausea","diarrhoea"],
    "Chicken pox":         ["itching","skin_rash","fatigue","lethargy","high_fever","swelled_lymph_nodes"],
    "Dengue":              ["skin_rash","chills","joint_pain","vomiting","fatigue","high_fever","headache"],
    "Typhoid":             ["chills","vomiting","fatigue","high_fever","headache","nausea","abdominal_pain"],
    "Hepatitis A":         ["joint_pain","vomiting","yellowish_skin","dark_urine","nausea","loss_of_appetite"],
    "Hepatitis B":         ["itching","fatigue","lethargy","yellowish_skin","dark_urine","loss_of_appetite"],
    "Hepatitis C":         ["fatigue","yellowish_skin","nausea","loss_of_appetite","family_history"],
    "Hepatitis D":         ["joint_pain","vomiting","fatigue","yellowish_skin","dark_urine","nausea"],
    "Hepatitis E":         ["joint_pain","vomiting","fatigue","high_fever","yellowish_skin","dark_urine"],
    "Alcoholic hepatitis": ["vomiting","yellowish_skin","abdominal_pain","swelling_of_stomach","history_of_alcohol_consumption"],
    "Tuberculosis":        ["chills","vomiting","fatigue","weight_loss","cough","high_fever","breathlessness"],
    "Common Cold":         ["continuous_sneezing","chills","fatigue","cough","high_fever","headache","swelled_lymph_nodes"],
    "Pneumonia":           ["chills","fatigue","cough","high_fever","breathlessness","sweating","malaise"],
    "Dimorphic hemorrhoids":["constipation","pain_during_bowel_movements","pain_in_anal_region","bloody_stool"],
    "Heart attack":        ["vomiting","breathlessness","sweating","chest_pain"],
    "Varicose veins":      ["fatigue","cramps","bruising","obesity","swollen_legs","swollen_blood_vessels"],
    "Hypothyroidism":      ["fatigue","weight_gain","cold_hands_and_feets","mood_swings","lethargy","dizziness"],
    "Hyperthyroidism":     ["fatigue","mood_swings","weight_loss","restlessness","sweating","diarrhoea"],
    "Hypoglycemia":        ["fatigue","anxiety","cold_hands_and_feets","sweating","headache","nausea","blurred_and_distorted_vision"],
    "Osteoarthritis":      ["joint_pain","neck_pain","knee_pain","hip_joint_pain","swelling_joints","painful_walking"],
    "Arthritis":           ["muscle_weakness","stiff_neck","swelling_joints","movement_stiffness","painful_walking"],
    "Vertigo":             ["vomiting","headache","nausea","spinning_movements","loss_of_balance","unsteadiness"],
    "Acne":                ["skin_rash","pus_filled_pimples","blackheads","scurring"],
    "Urinary tract infection":["burning_micturition","bladder_discomfort","foul_smell_of_urine","continuous_feel_of_urine"],
    "Psoriasis":           ["skin_rash","joint_pain","skin_peeling","silver_like_dusting","small_dents_in_nails"],
    "Impetigo":            ["skin_rash","high_fever","blister","red_sore_around_nose","yellow_crust_ooze"],
}

ALL_SYMPTOMS = sorted(set(s for symptoms in DISEASES.values() for s in symptoms))

def build_dataset(samples_per_disease=60):
    rows = []
    for disease, symptoms in DISEASES.items():
        for _ in range(samples_per_disease):
            row = {s: 0 for s in ALL_SYMPTOMS}
            # Always include core symptoms
            for s in symptoms:
                row[s] = 1
            # Randomly drop 1-2 symptoms to add variance
            drop = np.random.choice(symptoms, size=min(2, len(symptoms)-1), replace=False)
            for s in drop:
                row[s] = 0
            row["prognosis"] = disease
            rows.append(row)
    return pd.DataFrame(rows)


def train():
    print("=" * 55)
    print("  CHRMS — Disease Prediction Model Training")
    print("  Paper: Cloud-based Healthcare Resource Mgmt")
    print("=" * 55)

    print("\n[1/5] Building dataset...")
    df = build_dataset(samples_per_disease=80)
    print(f"      Samples : {len(df)}")
    print(f"      Features: {len(ALL_SYMPTOMS)} symptoms")
    print(f"      Classes : {df['prognosis'].nunique()} diseases")

    print("\n[2/5] Encoding labels...")
    le = LabelEncoder()
    X = df[ALL_SYMPTOMS].values
    y = le.fit_transform(df["prognosis"])

    print("\n[3/5] Train/test split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[4/5] Training Random Forest (200 trees)...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    print("\n[5/5] Evaluating...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"      Accuracy: {acc * 100:.2f}%")

    # Save artifacts
    with open(os.path.join(MODEL_DIR, "disease_model.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODEL_DIR, "symptoms_list.json"), "w") as f:
        json.dump(ALL_SYMPTOMS, f, indent=2)

    print("\n✅ Saved:")
    print("   model/disease_model.pkl")
    print("   model/label_encoder.pkl")
    print("   model/symptoms_list.json")
    print("\n🚀 Run next: python api/app.py")
    print("=" * 55)


if __name__ == "__main__":
    train()
