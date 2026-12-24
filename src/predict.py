"""Inference helpers for the trained email spam classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.explain import explain_prediction
from src.preprocess import extract_display_signals

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"


def load_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load the serialized model pipeline and associated metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def predict_email(
    subject: str,
    body: str,
    threshold_mode: str = "balanced",
    custom_threshold: float | None = None,
    bundle: dict[str, Any] | None = None,
    top_k: int = 12,
) -> dict[str, Any]:
    """Classify an email and return exact token-level explanations."""
    if bundle is None:
        bundle = load_bundle()

    pipeline = bundle["pipeline"]
    thresholds: dict[str, float] = bundle["thresholds"]

    if custom_threshold is not None:
        threshold = float(custom_threshold)
        mode_label = "custom"
    else:
        threshold = float(thresholds.get(threshold_mode, thresholds["balanced"]))
        mode_label = threshold_mode

    df = pd.DataFrame([{"subject": subject or "", "body": body or ""}])
    proba = pipeline.predict_proba(df)[0]
    spam_prob = float(proba[1])
    is_spam = spam_prob >= threshold

    explanation = explain_prediction(pipeline, subject=subject, body=body, top_k=top_k)
    signals = extract_display_signals(subject, body)

    return {
        "is_spam": is_spam,
        "label": "SPAM" if is_spam else "HAM (Not Spam)",
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(1.0 - spam_prob, 4),
        "threshold_used": round(threshold, 4),
        "threshold_mode": mode_label,
        "model_name": bundle["display_name"],
        "feature_set": bundle["feature_set_label"],
        "signals": signals,
        "explanation": explanation,
    }
