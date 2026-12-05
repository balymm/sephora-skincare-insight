# Architecture: Skincare Insight

This document describes how the code base is organised, how data flows through it, and how the pieces depend on each other. For setup and run order see `README.md`.

## 1. Overview

The project has three layers:

1. **Offline pipeline (`src/`).** Loads raw CSV files, cleans them, builds features, trains models, picks a threshold, evaluates, and writes artefacts to `models/`, `reports/` and `logs/`.
2. **Inference layer (`src/predict.py`, `src/recommend.py`).** Loads saved artefacts and scores new input. Shared by the API and the demo, so both use identical preprocessing.
3. **Serving layer (`app/`).** A FastAPI service and a Streamlit demo. Both read the saved artefacts and never retrain.

Nothing in the serving layer touches the raw data. The only contract between the layers is the set of files in `models/` and their metadata.

```
                    +---------------------------+
 data/raw/*.csv --> |  OFFLINE PIPELINE (src/)  |
 (Kaggle, manual    |  data -> features -> train|
  or scripts/)      |  -> threshold -> evaluate |
                    +-------------+-------------+
                                  |
          writes                  v
   models/review_model_v1.joblib  (v1 model, meta)
   models/review_model_v2.joblib  (v2 model, meta)
   models/ingredient_index.joblib (recommender)
   reports/  (model card, error analysis, RQ results)
   logs/     (one file per training run)
                                  |
                                  | reads
                                  v
                    +---------------------------+
                    |  INFERENCE (predict.py,   |
                    |  recommend.py)            |
                    +------+------------+-------+
                           |            |
                           v            v
                    +------------+ +-------------------+
                    | app/api.py | | app/streamlit_app |
                    | FastAPI    | | Streamlit demo    |
                    +------------+ +-------------------+
```

## 2. Module map

### 2.1 Configuration

**`src/config.py`** holds every path and constant the rest of the code uses:
- file locations: `data/raw/`, `models/`, `reports/`, `logs/`;
- the model registry `MODEL_REGISTRY`, which maps each version (`v1`, `v2`) to its model and metadata files;
- `MODEL_VERSION` (the version the current training run produces), `RANDOM_STATE = 42`, `POSITIVE_RATING_THRESHOLD = 4`, the MLflow experiment name.

No other module hard-codes paths or version numbers.

### 2.2 Data (`src/data.py`)

| Function | Responsibility |
|---|---|
| `load_products()` | Reads `product_info.csv`, checks required columns. |
| `load_reviews()` | Reads all `reviews_*.csv` files with `usecols` restricted to the needed columns, to keep memory low. |
| `clean_reviews(df)` | Deduplicates, drops invalid ratings and empty text, creates `label`. |
| `join_products(reviews, products)` | Adds `product_subcategory` (from `secondary_category`) and `price_usd`. |
| `build_modeling_table()` | Full path from raw files to the modelling table. |

### 2.3 Features (`src/features.py`)

- `to_model_frame(df)` builds the model input: `text` (title plus body), `skin_type`, `product_subcategory`, `price_log`, `review_words`. Columns are listed in `MODEL_INPUT_COLS`. Leakage columns are never copied into this frame.
- `build_text_block(use_char, max_word_features, max_char_features)` returns word TF-IDF, or a `FeatureUnion` of word and character TF-IDF when `use_char=True`.
- `build_preprocessor(...)` combines the text block, one-hot encoding for categorical columns and scaling for numeric columns in a `ColumnTransformer`.
- `build_pipeline(classifier, use_char)` wraps the preprocessor and a classifier in a scikit-learn `Pipeline`. This is the object that gets saved, so inference uses exactly the training preprocessing.

### 2.4 Training (`src/train.py`)

| Function | Responsibility |
|---|---|
| `make_splits(df)` | Stratified 70/15/15 split. Used by training and by error analysis, so the test set is identical in both. |
| `candidate_models()` | Returns the candidates and their hyperparameter grids. SGD is in v1 only. |
| `scores(model, X)` | Uses `predict_proba` when available, otherwise `decision_function`. |
| `best_threshold(y, score)` | Picks the threshold that maximises F1 on the given split. |
| `evaluate(score, y, threshold)` | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC. |
| `default_threshold(model)` | 0.5 for probabilistic models, 0.0 for decision-function models. |
| `v1_reference()` | Reads v1 metrics so the v2 model card can show the comparison. |
| `code_version()` | Git short hash, with `+dirty` when there are uncommitted changes. |
| `write_model_card(meta)` | Writes `reports/model_card_<version>.md`. |
| `main(sample, use_char, log_file)` | Orchestrates one training run. |

Training flow inside `main`:
1. `build_modeling_table()`, optional subsample.
2. `make_splits`.
3. For each candidate: fit (with `GridSearchCV` where a grid exists, 3 folds, scoring average precision), score train and validation, compute the validation threshold, log to MLflow.
4. Select the candidate with the highest validation PR-AUC.
5. Evaluate the selected model on the test split once.
6. Save the model with its metadata JSON, write the model card, rebuild the ingredient index.

Every run is logged to `logs/train_v2_<timestamp>.log` through a small tee class that writes to the console and the file at the same time.

### 2.5 Error analysis (`src/error_analysis.py`)

Loads the saved v2 model and its metadata, rebuilds the test split with `make_splits` (same seed, same data), and recomputes predictions. It does **not** retrain. It writes false-positive and false-negative CSVs and a JSON summary grouped by review length, skin type and product subcategory.

### 2.6 Inference (`src/predict.py`)

| Function | Responsibility |
|---|---|
| `available_versions()` | Versions whose model and metadata files both exist. |
| `default_version()` | Newest available version (v2 if present, else v1). |
| `load_model(version)`, `load_meta(version)` | Cached loading. v1 metadata gets a default threshold. |
| `model_info(version)` | Short summary for the API and the sidebar. |
| `predict_review(...)` | Builds a one-row frame, runs `to_model_frame`, scores with the chosen version and labels with that version's threshold. |

### 2.7 Recommender (`src/recommend.py`)

- `split_ingredients(text)` parses the Sephora ingredient field with `ast.literal_eval`, lowercases and splits tokens. It is module-level so the fitted object can be pickled.
- `IngredientIndex` holds the fitted TF-IDF vectoriser, the L2-normalised product matrix and product metadata. Its methods `similar_to_product` and `similar_to_ingredients` return the top-k products by cosine similarity.
- `build_index(products)`, `save_index(index)`, `load_index()`.

Because rows are L2-normalised, the dot product between a query and the matrix is the cosine similarity.

### 2.8 Serving (`app/`)

**`app/api.py` (FastAPI).**

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check. |
| `GET /versions` | Available model versions and their summaries. |
| `POST /predict` | Scores one review. Optional `version`; 400 for unknown version, 503 if no model is trained. |
| `POST /similar` | Top-k products for an ingredient list (`ingredients`, `k`). |

**`app/streamlit_app.py` (Streamlit).**
- Sidebar: version selector, algorithm, threshold, training time, git commit, comparison table of test metrics.
- Tab 1: review sentiment, calls `predict_review`.
- Tab 2: ingredient similarity, calls `load_index().similar_to_ingredients`.

The demo imports the same functions as the API, so both show identical results.

### 2.9 Scripts and analysis

- `scripts/download_data.py`: optional Kaggle download through `kagglehub`.
- `scripts/ablation_rq.py`: research-question ablations (text only, metadata only, text plus metadata) and the ingredient-similarity check. Writes `reports/rq_results.*`.

### 2.10 Tests (`tests/test_pipeline.py`)

Seven tests cover cleaning and deduplication, label creation, the product join, the absence of leakage columns, ingredient parsing, ingredient similarity ordering, threshold selection and a smoke test of the word-plus-character preprocessor.

## 3. Data flow in detail

1. **Raw to modelling table.** `reviews_*.csv` and `product_info.csv` become one table with `label`, `text`, `skin_type`, `product_subcategory`, `price_usd`.
2. **Split.** The table is split once into train, validation and test, stratified by label.
3. **Fit.** Each candidate pipeline is fitted on the training split only. Hyperparameters are chosen by cross-validation inside the training split.
4. **Select and threshold.** The best candidate by validation PR-AUC is picked. Its threshold is chosen on the validation split. Neither step touches the test split.
5. **Evaluate once.** The test split is scored with the chosen threshold.
6. **Persist.** The pipeline (preprocessor plus classifier) is saved with `joblib`, the metadata with the threshold, metrics, features, code commit and log file name is saved as JSON.
7. **Serve.** The API and the demo load the pipeline and metadata for the requested version and score input in the same way as training.

## 4. Artefacts and what depends on them

| File | Written by | Read by |
|---|---|---|
| `models/review_model_v2.joblib` | `src.train` | `predict.py`, `error_analysis.py` |
| `models/review_model_v2_meta.json` | `src.train` | `predict.py`, `error_analysis.py`, Streamlit sidebar |
| `models/review_model.joblib`, `review_model_meta.json` | v1 run | `predict.py`, comparison table |
| `models/ingredient_index.joblib` | `src.train` (`save_index`) | `recommend.py`, API `/similar`, Streamlit tab 2 |
| `reports/model_card_v2.md` | `src.train` | people only (documentation) |
| `reports/errors_v2_*.csv`, `error_summary_v2.json` | `error_analysis.py` | people only (documentation, report) |
| `reports/rq_results.*` | `scripts/ablation_rq.py` | people only (report) |
| `logs/train_v2_*.log` | `src.train` | people only (audit) |

Keeping the model and the metadata in separate files, with the threshold inside the metadata, means the demo can change threshold or version without retraining.

## 5. Design decisions

- **One preprocessing definition.** Training and inference both call `to_model_frame` and the saved pipeline. A mismatch between them is the most common way such projects break; this design avoids it. Two past deployment errors came from copies of this logic drifting apart, which is why the shared function matters.
- **No retraining in serving.** Serving loads artefacts only. Retraining is an explicit offline step.
- **Leakage excluded at the source.** The leakage columns never enter `to_model_frame`, so no later step can use them by accident.
- **Threshold separate from the model.** The threshold is post-training processing, stored with the metadata. Changing it does not change the weights.
- **Versions side by side.** The registry lets v1 and v2 coexist. The comparison table and the version selector depend on that.
- **Memory and time bounds.** Column selection on load, subsampling option, `n_jobs=1` in grid search, and `max_features` caps on the TF-IDF vocabularies all exist because the full data is large for a laptop.

## 6. Known limitations of the architecture

- The inference code and the training code both import from `src/features.py`. Any change there changes both. The saved v1 model stores its own fitted pipeline, but `predict_review` still builds the input with the current `to_model_frame`. Before relying on v1 in the demo after future changes to `features.py`, check that v1 still scores correctly. Its metadata does not record its feature list, so this cannot be confirmed from the metadata alone.
- Ingredient index and review model are trained in the same run. Retraining the review model without rebuilding the index is possible but not automated.
- The hosted demo needs the artefacts committed to the repository. There is no separate artefact store.
- No continuous integration is set up. Tests run locally with `pytest`.
