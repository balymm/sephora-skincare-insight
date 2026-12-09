"""FastAPI service: review sentiment prediction and ingredient-based product similarity.

Run from the project root:
    uvicorn app.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.predict import available_versions, default_version, model_info, predict_review  # noqa: E402
from src.recommend import load_index  # noqa: E402

app = FastAPI(
    title="Sephora review insight API",
    description="Предсказание тональности отзыва (версии v1, v2 и v3) и поиск похожих средств по составу.",
    version="2.0.0",
)


class ReviewIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000, examples=["Love this cream, my skin feels soft!"])
    title: str = Field("", max_length=200)
    skin_type: str = Field("unknown", max_length=50)
    price_usd: float = Field(0.0, ge=0)
    product_subcategory: str = Field("unknown", max_length=100, examples=["Moisturizers"])
    version: str | None = Field(None, examples=["v3"], description="v1, v2 или v3; по умолчанию — новейшая доступная")


class IngredientsIn(BaseModel):
    ingredients: str = Field(..., min_length=3, examples=["Water, Glycerin, Niacinamide, Dimethicone"])
    k: int = Field(5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok", "available_versions": available_versions(), "default_version": _default_or_none()}


@app.get("/versions")
def versions():
    """Every served model version with its threshold, test metrics and the code commit it came from."""
    return [model_info(v) for v in available_versions()]


@app.post("/predict")
def predict(review: ReviewIn):
    try:
        return predict_review(
            text=review.text,
            title=review.title,
            skin_type=review.skin_type,
            price_usd=review.price_usd,
            product_subcategory=review.product_subcategory,
            version=review.version,
        )
    except ValueError as exc:  # unknown version
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:  # version not trained yet
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/similar")
def similar(body: IngredientsIn):
    try:
        index = load_index()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Индекс не найден, запустите src.train") from exc
    result = index.similar_to_ingredients(body.ingredients, k=body.k)
    return result.to_dict(orient="records")


def _default_or_none():
    try:
        return default_version()
    except FileNotFoundError:
        return None
