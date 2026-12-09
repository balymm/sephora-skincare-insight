"""Central configuration: paths and constants shared by training, API and app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"
PRODUCTS_CSV = DATA_DIR / "product_info.csv"
REVIEWS_GLOB = "reviews_*.csv"

# Model versions:
#   v1 - word TF-IDF, default threshold (artifacts: models/review_model.joblib, *_meta.json)
#   v2 - word + character TF-IDF, validation-tuned decision threshold
#   v3 - v2 plus ComplementNB and a structured decision tree as candidates, and two new
#        features (exclamation count, upper-case ratio); selection by validation PR-AUC (current)
MODEL_VERSION = "v3"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / f"review_model_{MODEL_VERSION}.joblib"
MODEL_META_PATH = MODELS_DIR / f"review_model_{MODEL_VERSION}_meta.json"
V1_MODEL_PATH = MODELS_DIR / "review_model.joblib"
V1_META_PATH = MODELS_DIR / "review_model_meta.json"  # kept for the v1 vs v2 comparison
V2_MODEL_PATH = MODELS_DIR / "review_model_v2.joblib"
V2_META_PATH = MODELS_DIR / "review_model_v2_meta.json"
RECOMMENDER_PATH = MODELS_DIR / "ingredient_index.joblib"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"

# Every model version that the API and the Streamlit demo can serve: (model path, meta path)
MODEL_REGISTRY = {
    "v1": (V1_MODEL_PATH, V1_META_PATH),
    "v2": (V2_MODEL_PATH, V2_META_PATH),
    "v3": (MODEL_PATH, MODEL_META_PATH),
}

RANDOM_STATE = 42
POSITIVE_RATING_THRESHOLD = 4  # rating >= 4 -> positive review (label 1)
MLFLOW_EXPERIMENT = "sephora-review-sentiment"
