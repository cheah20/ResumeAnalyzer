"""Guess the career field with our TF-IDF + linear SVM model (45 fields)."""

from pathlib import Path

import joblib

MODEL_FILE = Path(__file__).parent / "model" / "career_model.joblib"


def _load_model():
    try:
        # joblib can run code, only load our own file
        return joblib.load(MODEL_FILE)
    except Exception as error:
        print(f"Career model not loaded: {error}")
        return None


MODEL = _load_model()


def predict_careers(text, top=3):
    """Top fields as (name, probability). Empty if no text or model."""
    if MODEL is None or not text or not text.strip():
        return []
    probabilities = MODEL.predict_proba([text])[0]
    best = probabilities.argsort()[::-1][:top]
    return [(str(MODEL.classes_[i]), float(probabilities[i])) for i in best]
