"""Content-based product similarity from ingredient lists (TF-IDF + cosine similarity)."""
from __future__ import annotations

import ast
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import RECOMMENDER_PATH


def split_ingredients(text: str) -> list[str]:
    """Turn an ingredient field into lowercase ingredient tokens.

    Sephora stores the field as a Python list literal, e.g.
    "['Capri Eau de Parfum:', 'Alcohol Denat., Parfum, Linalool']",
    but plain comma-separated strings are also accepted.
    Module-level so the fitted index pickles cleanly.
    """
    if not isinstance(text, str):
        return []
    try:
        parsed = ast.literal_eval(text)
        parts = [str(p) for p in parsed] if isinstance(parsed, (list, tuple)) else [text]
    except (ValueError, SyntaxError):
        parts = [text]
    tokens = []
    for part in parts:
        for tok in part.split(","):
            tok = tok.strip().rstrip(":").strip().lower()
            if tok:
                tokens.append(tok)
    return tokens


@dataclass
class IngredientIndex:
    vectorizer: TfidfVectorizer
    matrix: object  # scipy sparse, L2-normalised rows
    products: pd.DataFrame  # product_id, product_name, brand_name, price_usd, primary_category

    def similar_to_product(self, product_id, k: int = 5) -> pd.DataFrame:
        idx = self.products.index[self.products["product_id"] == product_id]
        if len(idx) == 0:
            raise KeyError(f"product_id {product_id} не найден")
        return self._top_k(self.matrix[self.products.index.get_loc(idx[0])], k, exclude=idx[0])

    def similar_to_ingredients(self, ingredients_text: str, k: int = 5) -> pd.DataFrame:
        query = self.vectorizer.transform([ingredients_text])
        return self._top_k(query, k)

    def _top_k(self, query_vec, k: int, exclude=None) -> pd.DataFrame:
        # rows are L2-normalised, so the dot product is the cosine similarity
        sims = np.asarray((self.matrix @ query_vec.T).todense()).ravel()
        if exclude is not None:
            sims[self.products.index.get_loc(exclude)] = -1
        top = np.argsort(-sims)[:k]
        result = self.products.iloc[top].copy()
        result["cosine_similarity"] = sims[top].round(3)
        return result.reset_index(drop=True)


def build_index(products: pd.DataFrame) -> IngredientIndex:
    prods = products.dropna(subset=["ingredients"]).drop_duplicates("product_id").reset_index(drop=True)
    vectorizer = TfidfVectorizer(tokenizer=split_ingredients, token_pattern=None, lowercase=False)
    matrix = vectorizer.fit_transform(prods["ingredients"])
    keep = ["product_id", "product_name", "brand_name", "price_usd", "primary_category"]
    keep = [c for c in keep if c in prods.columns]
    return IngredientIndex(vectorizer, matrix, prods[keep])


def save_index(index: IngredientIndex) -> None:
    RECOMMENDER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index, RECOMMENDER_PATH)


def load_index() -> IngredientIndex:
    return joblib.load(RECOMMENDER_PATH)
