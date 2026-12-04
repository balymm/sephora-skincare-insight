"""Feature engineering and the sklearn preprocessing shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEXT_COL = "text"
CAT_COLS = ["skin_type", "product_subcategory"]
NUM_COLS = ["price_log", "review_words"]
MODEL_INPUT_COLS = [TEXT_COL, *CAT_COLS, *NUM_COLS]


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build engineered features from raw review and product columns.

    Engineered features:
      - text: review title + body (the main signal)
      - price_log: log(1 + price), price is heavily right-skewed
      - review_words: review length in words (short reviews carry less signal)
    Post-review signals (helpfulness counts, is_recommended) are NOT used: they are
    only known after a review is read, so they would leak the label.
    """
    out = pd.DataFrame(index=df.index)
    title = df["review_title"].fillna("").astype(str) if "review_title" in df else ""
    out[TEXT_COL] = (title + " " + df["review_text"].fillna("").astype(str)).str.strip()
    out["skin_type"] = df["skin_type"].fillna("unknown").astype(str) if "skin_type" in df else "unknown"
    out["product_subcategory"] = (
        df["product_subcategory"].fillna("unknown").astype(str) if "product_subcategory" in df else "unknown"
    )
    price = pd.to_numeric(df["price_usd"], errors="coerce").fillna(0).clip(lower=0)
    out["price_log"] = np.log1p(price)
    # count non-space runs without building a token list per review (memory-friendly)
    out["review_words"] = out[TEXT_COL].str.count(r"\S+").fillna(0)
    return out[MODEL_INPUT_COLS]


def build_text_block(use_char: bool, max_word_features: int, max_char_features: int):
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=max_word_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    if not use_char:
        return word
    # Character n-grams are robust to typos and slang ("moisturized", "shit"),
    # which word tokens often miss.
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=5,
        max_features=max_char_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_preprocessor(
    use_char: bool = True,
    max_word_features: int = 100_000,
    max_char_features: int = 100_000,
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("text", build_text_block(use_char, max_word_features, max_char_features), TEXT_COL),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )


def build_pipeline(classifier, use_char: bool = True) -> Pipeline:
    return Pipeline([("features", build_preprocessor(use_char=use_char)), ("clf", classifier)])
