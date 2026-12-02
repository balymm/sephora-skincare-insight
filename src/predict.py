"""Inference helpers used by both the FastAPI service and the Streamlit app."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.features import to_model_frame
from src.train import scores


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. Сначала выполните `python -m src.train`."
        )
    return joblib.load(MODEL_PATH)


def predict_review(
    text: str,
    title: str = "",
    skin_type: str = "unknown",
    price_usd: float = 0.0,
    primary_category: str = "unknown",
) -> dict:
    """Probability that a review is positive (rating >= 4) and the hard label."""
    frame = pd.DataFrame(
        [
            {
                "review_title": title,
                "review_text": text,
                "skin_type": skin_type,
                "primary_category": primary_category,
                "price_usd": price_usd,
            }
        ]
    )
    X = to_model_frame(frame)
    model = load_model()
    prob = float(scores(model, X)[0]) if hasattr(model, "predict_proba") else None
    label = int(model.predict(X)[0])
    return {
        "label": label,
        "label_text": "positive" if label == 1 else "negative",
        "positive_probability": prob,
    }
