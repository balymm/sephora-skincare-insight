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

from src.predict import predict_review  # noqa: E402
from src.recommend import load_index  # noqa: E402

app = FastAPI(
    title="Sephora review insight API",
    description="Предсказание тональности отзыва и поиск похожих средств по составу.",
    version="1.0.0",
)


class ReviewIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000, examples=["Love this cream, my skin feels soft!"])
    title: str = Field("", max_length=200)
    skin_type: str = Field("unknown", max_length=50)
    price_usd: float = Field(0.0, ge=0)
    primary_category: str = Field("unknown", max_length=100)


class IngredientsIn(BaseModel):
    ingredients: str = Field(..., min_length=3, examples=["Water, Glycerin, Niacinamide, Dimethicone"])
    k: int = Field(5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(review: ReviewIn):
    try:
        return predict_review(
            text=review.text,
            title=review.title,
            skin_type=review.skin_type,
            price_usd=review.price_usd,
            primary_category=review.primary_category,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/similar")
def similar(body: IngredientsIn):
    try:
        index = load_index()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Индекс не найден, запустите src.train") from exc
    result = index.similar_to_ingredients(body.ingredients, k=body.k)
    return result.to_dict(orient="records")
