"""Predict the career field of a resume with our trained model.

The model is a scikit-learn pipeline: TF-IDF (words and word pairs) followed by
a linear SVM with calibrated probabilities. It knows 45 career fields. See
README.md for the data and the model comparison, and model/metrics.json
for the full test results.

The model says which field a resume looks like. It does not use the job
description and does not change the match score.
"""

from pathlib import Path

import joblib

MODEL_FILE = Path(__file__).parent / "model" / "career_model.joblib"


def _load_model():
    """Load the model once. Return None if it cannot be loaded."""
    try:
        # A joblib file can run code when loaded, so only load our own model.
        return joblib.load(MODEL_FILE)
    except Exception as error:
        print(f"Career model not loaded: {error}")
        return None


MODEL = _load_model()


def predict_careers(text, top=3):
    """Return the most likely career fields of a resume.

    Args:
        text: plain text of the resume.
        top: how many fields to return.

    Returns:
        A list of (field name, probability from 0.0 to 1.0), best first.
        The list is empty if there is no text or no model.
    """
    if MODEL is None or not text or not text.strip():
        return []
    probabilities = MODEL.predict_proba([text])[0]
    best = probabilities.argsort()[::-1][:top]
    return [(str(MODEL.classes_[i]), float(probabilities[i])) for i in best]
