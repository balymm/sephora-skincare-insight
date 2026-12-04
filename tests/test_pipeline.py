"""Smoke tests for cleaning, feature building and the ingredient index. Run: pytest -q"""
import pandas as pd

from src.data import clean_reviews, join_products
from src.features import MODEL_INPUT_COLS, to_model_frame
from src.recommend import build_index, split_ingredients


def _raw_reviews():
    return pd.DataFrame(
        {
            "product_id": [1, 1, 1, 2, 2, 2],
            "author_id": ["a", "a", "b", "c", "d", "e"],
            "submission_time": ["2020-01-01"] * 6,
            "rating": [5, 5, 2, 4, None, 3],
            "review_title": ["great", "great", None, "ok", "x", "y"],
            "review_text": ["love it", "love it", "bad product", "fine product", "no rating", "  "],
            "skin_type": ["dry", "dry", None, "oily", "oily", "dry"],
        }
    )


def test_clean_reviews_dedupes_drops_bad_rows_and_labels():
    df = clean_reviews(_raw_reviews())
    # kept: 5-star (after dedupe), 2-star, 4-star; dropped: duplicate, missing rating, empty text
    assert len(df) == 3
    assert df.loc[df["rating"] == 5, "label"].item() == 1
    assert df.loc[df["rating"] == 4, "label"].item() == 1
    assert df.loc[df["rating"] == 2, "label"].item() == 0


def test_join_products_attaches_category_and_price():
    reviews = clean_reviews(_raw_reviews())
    products = pd.DataFrame(
        {
            "product_id": [1, 2],
            "ingredients": ["Water, Glycerin", "Aqua, Niacinamide"],
            "primary_category": ["Skincare", "Skincare"],
            "secondary_category": ["Moisturizers", "Treatments"],
            "price_usd": [30.0, 55.0],
        }
    )
    joined = join_products(reviews, products)
    assert "product_subcategory" in joined.columns
    assert set(joined["product_subcategory"]) == {"Moisturizers", "Treatments"}
    assert joined["price_usd"].notna().all()


def test_model_frame_has_expected_columns_and_no_leakage():
    df = clean_reviews(_raw_reviews())
    df["price_usd"] = 20.0
    df["product_subcategory"] = "Moisturizers"
    frame = to_model_frame(df)
    assert list(frame.columns) == MODEL_INPUT_COLS
    assert (frame["review_words"] >= 0).all()
    assert "is_recommended" not in frame.columns


def test_ingredient_similarity_ranks_overlapping_products_first():
    products = pd.DataFrame(
        {
            "product_id": [1, 2, 3],
            "product_name": ["A", "B", "C"],
            "brand_name": ["x", "y", "z"],
            "price_usd": [10, 20, 30],
            "primary_category": ["c", "c", "c"],
            "ingredients": ["Water, Glycerin, Niacinamide", "Water, Glycerin, Panthenol", "Alcohol, Fragrance"],
        }
    )
    index = build_index(products)
    top = index.similar_to_product(1, k=2)
    assert top.iloc[0]["product_id"] == 2
    assert split_ingredients("Water, Glycerin ,") == ["water", "glycerin"]


def test_best_threshold_separates_classes_and_default_rules():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    from src.train import best_threshold, default_threshold

    y = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.45, 0.5, 0.8, 0.9])
    thr, f1 = best_threshold(y, score)
    assert 0.45 < thr <= 0.5  # first threshold with perfect F1 on this toy data
    assert f1 == 1.0
    assert default_threshold(LogisticRegression()) == 0.5
    assert default_threshold(LinearSVC()) == 0.0


def test_preprocessor_builds_word_and_char_features():
    import pandas as pd

    from src.features import build_preprocessor, to_model_frame

    rows = pd.DataFrame(
        {
            "review_title": ["great", "awful"] * 10,
            "review_text": ["moisturizer feels lovely", "this is terrible shit"] * 10,
            "skin_type": ["dry", "oily"] * 10,
            "product_subcategory": ["Moisturizers", "Serums"] * 10,
            "price_usd": [20.0, 40.0] * 10,
        }
    )
    X = to_model_frame(rows)
    pre = build_preprocessor(use_char=True, max_word_features=500, max_char_features=500)
    # min_df=5 in the char vectorizer needs a larger sample; relax it only for this smoke test
    pre.set_params(text__char__min_df=1)
    matrix = pre.fit_transform(X)
    assert matrix.shape[0] == 20
    assert matrix.shape[1] > 10


def test_split_ingredients_handles_sephora_list_literal():
    raw = "['Capri Eau de Parfum:', 'Alcohol Denat., Parfum, Linalool']"
    assert split_ingredients(raw) == ["capri eau de parfum", "alcohol denat.", "parfum", "linalool"]
    assert split_ingredients(None) == []
