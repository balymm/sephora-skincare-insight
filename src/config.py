"""Central configuration: paths and constants shared by training, API and app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"
PRODUCTS_CSV = DATA_DIR / "product_info.csv"
REVIEWS_GLOB = "reviews_*.csv"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "review_model.joblib"
MODEL_META_PATH = MODELS_DIR / "review_model_meta.json"
RECOMMENDER_PATH = MODELS_DIR / "ingredient_index.joblib"

RANDOM_STATE = 42
POSITIVE_RATING_THRESHOLD = 4  # rating >= 4 -> positive review (label 1)
MLFLOW_EXPERIMENT = "sephora-review-sentiment"
