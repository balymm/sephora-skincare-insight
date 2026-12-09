"""Inference helpers used by both the FastAPI service and the Streamlit app.

Several model versions can be served side by side (see MODEL_REGISTRY in src/config.py).
If no version is requested, the newest available one is used (v3, then v2, then v1).
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from src.config import MODEL_REGISTRY
from src.features import to_model_frame
from src.train import default_threshold, scores

PREFERRED_ORDER = ["v3", "v2", "v1"]


def available_versions() -> list[str]:
    """Versions whose model and meta files both exist, newest first."""
    present = {v for v, (model, meta) in MODEL_REGISTRY.items() if model.exists() and meta.exists()}
    return [v for v in PREFERRED_ORDER if v in present]


def default_version() -> str:
    versions = available_versions()
    if not versions:
        raise FileNotFoundError("Ни одна версия модели не найдена. Сначала выполните `python -m src.train`.")
    return versions[0]


def _check_version(version: str) -> None:
    if version not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная версия {version!r}. Доступны: {list(MODEL_REGISTRY)}")
    if version not in available_versions():
        raise FileNotFoundError(f"Версия {version} ещё не обучена: нет файлов в models/.")


@lru_cache(maxsize=4)
def load_model(version: str):
    _check_version(version)
    return joblib.load(MODEL_REGISTRY[version][0])


@lru_cache(maxsize=4)
def load_meta(version: str) -> dict:
    _check_version(version)
    meta = json.loads(MODEL_REGISTRY[version][1].read_text(encoding="utf-8"))
    # v1 metadata has no threshold: it used sklearn's default decision rule
    meta.setdefault("version", version)
    meta.setdefault("decision_threshold", default_threshold(load_model(version)))
    return meta


def model_info(version: str) -> dict:
    """Short, human-readable summary of one version, for the API and the demo sidebar."""
    meta = load_meta(version)
    test = meta.get("test", {})
    return {
        "version": version,
        "created_utc": meta.get("created_utc", "неизвестно"),
        "selected_model": meta.get("selected_model"),
        "decision_threshold": meta["decision_threshold"],
        "test_pr_auc": test.get("pr_auc"),
        "test_f1": test.get("f1"),
        "code_commit": meta.get("code_commit", "неизвестно"),
        "log_file": meta.get("log_file"),
    }


def predict_review(
    text: str,
    title: str = "",
    skin_type: str = "unknown",
    price_usd: float = 0.0,
    product_subcategory: str = "unknown",
    version: str | None = None,
) -> dict:
    """Score a review with one model version and label it with that version's threshold."""
    version = version or default_version()
    frame = pd.DataFrame(
        [
            {
                "review_title": title,
                "review_text": text,
                "skin_type": skin_type,
                "product_subcategory": product_subcategory,
                "price_usd": price_usd,
            }
        ]
    )
    X = to_model_frame(frame, extra=version >= "v3")  # v3 adds two features
    if version == "v1":
        X["primary_category"] = "Skincare"  # v1 was trained with this column (constant)
    model = load_model(version)
    meta = load_meta(version)
    score = float(scores(model, X)[0])
    threshold = float(meta["decision_threshold"])
    label = int(score >= threshold)
    return {
        "label": label,
        "label_text": "positive" if label == 1 else "negative",
        "positive_probability": score if hasattr(model, "predict_proba") else None,
        "decision_score": score,
        "decision_threshold": threshold,
        "model_version": version,
    }
