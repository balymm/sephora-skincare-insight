"""Loading, cleaning and joining the Sephora products and reviews tables."""
from __future__ import annotations

import glob

import pandas as pd

from src.config import DATA_DIR, POSITIVE_RATING_THRESHOLD, PRODUCTS_CSV, REVIEWS_GLOB

# Columns the pipeline relies on. If the downloaded Kaggle files use other names,
# this is the single place to adapt them.
REQUIRED_REVIEW_COLS = ["product_id", "rating", "review_text"]
REQUIRED_PRODUCT_COLS = ["product_id", "ingredients", "primary_category", "secondary_category", "price_usd"]
REVIEW_USECOLS = {
    "author_id",
    "rating",
    "submission_time",
    "review_text",
    "review_title",
    "skin_type",
    "product_id",
    "price_usd",
}


class DataNotFoundError(FileNotFoundError):
    pass


def load_products() -> pd.DataFrame:
    if not PRODUCTS_CSV.exists():
        raise DataNotFoundError(
            f"Не найден {PRODUCTS_CSV}. Положите product_info.csv в data/raw/ "
            "(см. раздел «Данные» в README)."
        )
    df = pd.read_csv(PRODUCTS_CSV)
    _check_columns(df, REQUIRED_PRODUCT_COLS, "product_info.csv")
    return df


def load_reviews() -> pd.DataFrame:
    paths = sorted(glob.glob(str(DATA_DIR / REVIEWS_GLOB)))
    if not paths:
        raise DataNotFoundError(
            f"Не найдены файлы {REVIEWS_GLOB} в {DATA_DIR}. См. раздел «Данные» в README."
        )
    # Read only the columns the pipeline uses: the full file is ~1M rows and memory matters.
    df = pd.concat(
        (pd.read_csv(p, usecols=lambda c: c in REVIEW_USECOLS, low_memory=False) for p in paths),
        ignore_index=True,
    )
    _check_columns(df, REQUIRED_REVIEW_COLS, "reviews_*.csv")
    return df


def _check_columns(df: pd.DataFrame, required: list[str], source: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"В {source} нет колонок {missing}. Проверьте версию датасета.")


def clean_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, invalid ratings and empty texts; add the binary label."""
    df = reviews.copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["review_title"] = df.get("review_title", pd.Series("", index=df.index)).fillna("")
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()

    df = df.dropna(subset=["rating", "product_id"])
    df = df[df["rating"].between(1, 5)]
    df = df[df["review_text"].str.len() > 0]

    dedup_keys = [c for c in ["product_id", "author_id", "submission_time", "review_text"] if c in df.columns]
    df = df.drop_duplicates(subset=dedup_keys)

    df["label"] = (df["rating"] >= POSITIVE_RATING_THRESHOLD).astype(int)
    return df.reset_index(drop=True)


def join_products(reviews: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Attach product category and price. Price from products wins if both exist."""
    # Ingredients are not joined here: long strings would bloat the 1M-row table.
    # The recommender reads them directly from product_info.csv.
    # primary_category is always "Skincare" for reviewed products (the dataset only covers
    # skincare reviews), so the informative level is secondary_category: Moisturizers, Cleansers, ...
    prod = products[["product_id", "primary_category", "secondary_category", "price_usd"]]
    prod = prod.drop_duplicates("product_id")
    prod = prod.rename(columns={"price_usd": "product_price_usd", "secondary_category": "product_subcategory"})
    df = reviews.merge(prod, on="product_id", how="left")
    if "price_usd" in df.columns:
        df["price_usd"] = df["product_price_usd"].fillna(df["price_usd"])
    else:
        df["price_usd"] = df["product_price_usd"]
    return df.drop(columns=["product_price_usd"])


def build_modeling_table() -> pd.DataFrame:
    """Full path from raw CSVs to the table used by training."""
    reviews = clean_reviews(load_reviews())
    products = load_products()
    return join_products(reviews, products)
