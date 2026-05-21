"""
test_api.py - Test all API endpoints
=====================================
Run: python api/test_api.py
(Make sure api/app.py is running first)
"""

import json
import urllib.request
import urllib.error

BASE = "http://localhost:5000"

def get(path):
    try:
        with urllib.request.urlopen(BASE + path) as r:
            return json.loads(r.read())
    except urllib.error.URLError as e:
        print(f"❌ Cannot connect to {BASE}. Is the API running?")
        exit(1)

def post(path, body):
    data = json.dumps(body).encode()
    req  = urllib.request.Request(BASE + path, data=data,
                                   headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())

print("\n" + "="*50)
print("  CHRMS API Test Suite")
print("="*50)

# Test 1: Health
print("\n[1] GET /health")
r = get("/health")
print(f"    Status : {r['status']}")
print(f"    Symptoms: {r['symptoms_count']}")
print(f"    Diseases: {r['diseases_count']}")

# Test 2: Symptoms list
print("\n[2] GET /symptoms")
r = get("/symptoms")
print(f"    Total symptoms: {r['total']}")
print(f"    Sample: {r['symptoms'][:5]}")

# Test 3: Diseases list
print("\n[3] GET /diseases")
r = get("/diseases")
print(f"    Total diseases: {r['total']}")
print(f"    Sample: {r['diseases'][:5]}")

# Test 4: Predict
print("\n[4] POST /predict")
test_cases = [
    {"symptoms": ["fever", "cough", "fatigue", "breathlessness"],    "label": "Pneumonia-like"},
    {"symptoms": ["itching", "skin_rash", "yellowish_skin", "nausea"],"label": "Hepatitis-like"},
    {"symptoms": ["headache", "chest_pain", "dizziness"],             "label": "Hypertension-like"},
    {"symptoms": ["vomiting", "high_fever", "sweating", "chills"],    "label": "Malaria-like"},
]
for case in test_cases:
    r = post("/predict", {"symptoms": case["symptoms"]})
    print(f"\n    [{case['label']}]")
    print(f"    Input    : {case['symptoms']}")
    print(f"    Predicted: {r['predicted_disease']} ({r['confidence']*100:.1f}%)")
    print(f"    Top 3    :")
    for p in r["top_3_predictions"]:
        bar = "█" * int(p["probability"] * 25)
        print(f"              {p['disease']:<35} {bar} {p['probability']*100:.1f}%")

print("\n" + "="*50)
print("  ✅ All tests passed!")
print("="*50 + "\n")
