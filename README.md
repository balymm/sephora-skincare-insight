# Skincare Insight: Sephora Review Sentiment and Ingredient Similarity

Final project for the **Data Mining** course at KBTU. Task type: **Text Mining and NLP** (section D).

**Team:** Sekenova Balym (23B031433), Utemuratova Zhaniya, Yermek Daryn

---

## 1. Problem Statement

Cosmetics shoppers rely on reviews, but reviews are numerous, unstructured and uneven in quality. This project addresses two problems:

1. **Review sentiment classification.** Given the review text, skin type, price and product subcategory, predict whether a review is positive (rating 4–5) or negative (rating 1–3).
2. **Ingredient-based product similarity.** Products are compared by their ingredient lists using TF-IDF over ingredient tokens and cosine similarity.

**Project goals**
- Build a reproducible pipeline from raw CSV files to a trained model and a deployed demo.
- Compare a majority-class baseline with three linear classifiers on TF-IDF features.
- Guard against overfitting and keep the test set out of every selection decision.
- Expose the model through a REST API and a Streamlit application, with two model versions side by side.

**Research questions**

| # | Question | Status in this version |
|---|---|---|
| RQ1 | How much of the sentiment signal is carried by the review text alone? | Not isolated yet. The reported models use text plus metadata. A text-only ablation is listed under future work. |
| RQ2 | Do skin type and product subcategory add signal beyond the text? | Not isolated yet. Same reason as RQ1. |
| RQ3 | Do products with similar ingredient lists receive similar sentiment? | Not evaluated. The recommender is implemented, but no sentiment-consistency analysis has been run. |

---

## 2. Data

- **Source:** Kaggle, [nadyinky/sephora-products-and-skincare-reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- **Files:** `product_info.csv` (product metadata and ingredient lists), `reviews_*.csv` (review text, rating, author, date and feedback counts, split across several files).
- **Size after cleaning:** 1,092,444 reviews. The positive class share is **82.08%**.
- **Target:** `label = 1` if `rating >= 4`, otherwise `label = 0`.
- **Class imbalance:** handled with `class_weight="balanced"` in all linear models, and evaluated with PR-AUC and F1 rather than accuracy.

### 2.1 Leakage control

Some review columns are only known after a reader has already judged the review. They are excluded from the feature set:

- `is_recommended`: the reviewer's own recommendation, which is almost a copy of the label.
- `helpfulness`: votes that arrive after publication.
- `total_*_feedback_count`: the same kind of post-hoc signal.

`tests/test_pipeline.py` includes a check that the model input frame contains none of these columns.

### 2.2 Scope of the data

The dataset covers only the **Skincare** category: 2,351 of the 8,494 products in `product_info.csv`. Every review therefore has `primary_category = Skincare`, which is constant and was dropped (see 3.2). Conclusions apply to skincare, not to cosmetics in general.

### 2.3 Obtaining the data

The raw CSV files are **not stored in the repository** (see `.gitignore`). Two options:

**Option A: manual.** Download the dataset from Kaggle and place all CSV files in `data/raw/`.

**Option B: script.** Requires a Kaggle API token (`kaggle.json` in `%USERPROFILE%\.kaggle\` on Windows, or `~/.kaggle/` on macOS and Linux):

```bash
python scripts/download_data.py
```

---

## 3. Methodology

### 3.1 Cleaning (`src/data.py`)

1. Drop exact duplicates on (`product_id`, `author_id`, `submission_time`, `review_text`).
2. Drop rows with a missing or invalid rating and rows with empty review text.
3. Create the binary label from the rating.
4. Join product metadata on `product_id`. From the product table the pipeline keeps `secondary_category` (renamed to `product_subcategory`) and `price_usd`. Ingredient lists are not joined into the review table, which keeps memory use within a laptop budget.

Memory note: the full review table is loaded with `usecols` restricted to the columns the model needs. Word counts are computed with `str.count(r"\S+")` rather than by building token lists, because the naive approach ran out of memory on the full data.

### 3.2 Feature engineering (`src/features.py`)

Model input columns:

| Column | Type | Construction |
|---|---|---|
| `text` | free text | Review title and body concatenated with a space. Missing values become empty strings. |
| `skin_type` | categorical | Missing values replaced with `unknown`, then one-hot encoded. |
| `product_subcategory` | categorical | From `secondary_category` (e.g. Moisturizers, Cleansers, Treatments), missing replaced with `unknown`, then one-hot encoded. |
| `price_log` | numeric | `log(1 + price_usd)`, because price is strongly right-skewed. Standardised. |
| `review_words` | numeric | Number of whitespace-separated tokens in the review text. Standardised. |

Why `primary_category` was dropped: it is the same value (`Skincare`) for every row, so it carries no information. `secondary_category` replaces it as the product-type feature.

**Text representation**

| Version | Representation | Parameters |
|---|---|---|
| v1 | Word TF-IDF | unigrams and bigrams, `min_df=3`, `max_features=100,000`, `sublinear_tf=True`, `strip_accents="unicode"` |
| v2 | Word TF-IDF **and** character TF-IDF (`char_wb`) | as v1 for words; characters `ngram_range=(3, 5)`, `min_df=5`, `max_features=100,000` |

Character n-grams are added in v2 because reviews are short, informal and often contain typos, slang and abbreviations. Character n-grams still match "moisturiser" and "moisturizer", or "gooood", where word tokens do not match.

The final feature matrix has up to 200,000 text columns (word plus character) plus the one-hot columns and the two numeric columns.

### 3.3 Data splitting

- **Stratified** split by `label`, 70 / 15 / 15 (train / validation / test), with `random_state = 42`.
- Approximate sizes: 764,710 train, 163,867 validation, 163,867 test.
- The same `make_splits` function is used by training and by error analysis, so the test set is identical across steps.

### 3.4 Models and hyperparameter search (`src/train.py`)

| Candidate | Estimator | Search grid | Notes |
|---|---|---|---|
| Baseline | `DummyClassifier(strategy="most_frequent")` | none | Reference point. Its PR-AUC equals the positive share (0.82). |
| Logistic Regression | `LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)` | `C` in {0.5, 1.0, 4.0} | Probability output. |
| Linear SVM | `LinearSVC(class_weight="balanced", max_iter=5000)` | `C` in {0.1, 0.5, 1.0} | Decision-function output. |

- Hyperparameters are chosen with **`GridSearchCV`, 3 folds, scoring = average precision (PR-AUC)**, run **on the training split only**. The validation split is not used for `C`.
- v1 also trained an SGD classifier with modified Huber loss. It was the weakest candidate (validation F1 0.9559) and was removed in v2 to save training time.

### 3.5 Model selection

Among the fitted candidates, the model with the highest **validation PR-AUC** is selected. PR-AUC is used because the classes are imbalanced: a model that always predicts "positive" already reaches 82% accuracy, while PR-AUC is measured against the positive-class baseline.

### 3.6 Decision threshold (v2)

Default thresholds are poor for this data:

- Logistic Regression predicts "positive" at probability 0.5, which is tuned for balanced classes. With 82% positives, a lower threshold recovers more negatives at little cost.
- LinearSVC uses decision value 0, which has the same issue.

In v2 the threshold is chosen on the **validation split** to maximise F1, using `precision_recall_curve`. The test split is never used to choose it. The threshold is stored in `models/review_model_v2_meta.json` and applied by the API and the demo.

Threshold selection is **post-training processing**: model weights are not changed. Retraining with different features, as in the char-n-gram addition, is treated as tuning and produces a new model version.

### 3.7 Evaluation

- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC.
- Overfitting check: the gap between train and validation PR-AUC (`train − validation`) is logged for every candidate. A small gap indicates no meaningful overfitting.
- The **test split is evaluated once**, for the selected model, after all selection is complete.
- Error analysis (`src/error_analysis.py`) recomputes the test predictions of the saved v2 model without retraining. It groups errors by review length, skin type and product subcategory, and writes the false positives and false negatives to CSV.

### 3.8 Versioning and reproducibility

- **v1:** word TF-IDF, default threshold, four candidates including SGD. Artefacts: `models/review_model.joblib`, `models/review_model_meta.json`.
- **v2:** word plus character TF-IDF, validation-tuned threshold, three candidates. Artefacts: `models/review_model_v2.joblib`, `models/review_model_v2_meta.json`, `reports/model_card_v2.md`.
- Each v2 training run writes a timestamped log to `logs/train_v2_<timestamp>.log`.
- The metadata records the git commit of the code that produced the model (`code_commit`, with `+dirty` if the working tree had uncommitted changes), the features, the threshold rule and the log file name.
- MLflow experiment `sephora-review-sentiment`: each run is tagged `model_version`, and the v1 metrics are logged as a reference.

### 3.9 Ingredient similarity (`src/recommend.py`)

1. Parse the `ingredients` field. Sephora stores it as a Python list literal inside a string, so it is parsed with `ast.literal_eval`, not with string splitting.
2. Lowercase and strip trailing punctuation from each ingredient name.
3. Vectorise each product as a TF-IDF vector over its ingredient tokens.
4. L2-normalise the rows, so the dot product equals cosine similarity.
5. Return the top-k products by cosine similarity. Saved to `models/ingredient_index.joblib`.

---

## 4. Results

### 4.1 Version v1 (full data, default threshold)

Training on all 1,092,444 reviews. Source: `logs/train_full.log` and `models/review_model_meta.json`.

| Model | Validation PR-AUC | Validation F1 | Train–validation gap (PR-AUC) |
|---|---|---|---|
| baseline_majority | 0.8208 | 0.9016 | 0.0000 |
| logreg | **0.9956** | **0.9661** | 0.0029 |
| linear_svc | 0.9955 | 0.9645 | 0.0021 |
| sgd_modified_huber | 0.9941 | 0.9559 | 0.0028 |

Selected model: `logreg`. Test set:

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Validation | 0.9453 | 0.9834 | 0.9494 | 0.9661 | 0.9823 | 0.9956 |
| Test | 0.9451 | 0.9837 | 0.9488 | 0.9659 | 0.9825 | 0.9956 |

### 4.2 Version v2 (full data, validation-tuned threshold)

Source: `logs/train_v2_20261204_211851.log`, `models/review_model_v2_meta.json`, `reports/model_card_v2.md`.

**Candidates (validation split)**

| Model | Validation PR-AUC | F1 at default threshold | F1 at tuned threshold | Tuned threshold | Train–validation gap (PR-AUC) |
|---|---|---|---|---|---|
| baseline_majority | 0.8208 | 0.9016 | 0.9016 | 0.500 (default) | 0.0000 |
| **logreg** | **0.9957** | 0.9669 | **0.9728** | **0.2613** | 0.0031 |
| linear_svc | 0.9957 | 0.9652 | 0.9728 | −0.3407 | 0.0022 |

Selected model: **logreg**. The validation PR-AUC of logreg and linear_svc differ by less than 0.0001, so the choice between them is effectively a tie. Logistic Regression was kept because it was also the v1 model, which keeps the v1-to-v2 comparison like-for-like.

**Selected model on the test split (threshold 0.2613)**

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.9561 | 0.9719 | 0.9746 | **0.9733** | 0.9832 | **0.9958** |

With the default threshold of 0.5 on the same test split: F1 0.9675, precision 0.9840, recall 0.9514. The tuned threshold trades a small amount of precision for a larger gain in recall, which is the desired direction for a product that should not miss positive reviews.

**Comparison with v1 on the test split**

| Version | PR-AUC | F1 | Features | Threshold |
|---|---|---|---|---|
| v1 (logreg) | 0.9956 | 0.9659 | word TF-IDF | 0.5 |
| v2 (logreg) | 0.9958 | 0.9733 | word + char TF-IDF | 0.2613, tuned on validation |

The PR-AUC gain is +0.0002, which is small and within the range one might expect from a different random sample. The F1 gain (+0.0074) comes mostly from the threshold change. The v1 and v2 numbers should therefore be read as "a modest improvement", not as a large jump.

### 4.3 Error analysis (v2, test split, 163,867 reviews)

Source: `reports/error_summary_v2.json`, `reports/errors_v2_false_positives.csv`, `reports/errors_v2_false_negatives.csv`.

- Overall error rate: **4.39%**, with 3,784 false positives and 3,417 false negatives.
- By review length (words): the error rate rises with length.

| Length | Reviews | Error rate |
|---|---|---|
| 1–5 | 324 | 1.85% |
| 6–20 | 15,438 | 3.85% |
| 21–50 | 62,973 | 3.98% |
| 51+ | 85,132 | 4.81% |

Short reviews are easier, but there are few of them. Long reviews mix praise and complaints, which a linear model over n-grams handles poorly.

- By product subcategory (top 10 by volume), the highest error rates are:

| Subcategory | Reviews | Error rate |
|---|---|---|
| Self Tanners | 1,762 | 5.90% |
| Value & Gift Sets | 1,823 | 5.76% |
| Eye Care | 11,271 | 5.57% |
| Sunscreen | 6,097 | 5.20% |

  The lowest are Masks (3.51%) and Mini Size (3.58%).

- By skin type the error rate is almost flat (4.18%–4.46%), so skin type is not a source of systematic error.

---

## 5. Project Structure

```
final-project/
├── README.md                # this file
├── CONTRIBUTIONS.md         # contribution of each team member
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/                 # Kaggle CSV files (not committed)
├── models/                  # trained models and ingredient index (committed for the demo; rebuilt by src.train)
├── logs/
│   ├── train_full.log       # v1 full training output
│   └── train_v2_<timestamp>.log   # one file per v2 run
├── reports/                 # v2 model card, error CSVs, error summary JSON
├── scripts/
│   └── download_data.py     # dataset download via kagglehub
├── src/
│   ├── config.py            # paths and constants
│   ├── data.py              # loading, cleaning, joining
│   ├── features.py          # feature construction and preprocessing
│   ├── train.py             # training, model selection, threshold, MLflow, model card
│   ├── predict.py           # inference for the API and the demo
│   ├── error_analysis.py    # error breakdown for v2 on the test split
│   └── recommend.py         # ingredient TF-IDF and cosine similarity
├── app/
│   ├── api.py               # FastAPI service
│   └── streamlit_app.py     # Streamlit demo
└── tests/
    └── test_pipeline.py     # tests for cleaning, features, thresholds and recommendations
```

---

## 6. Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 7. How to Run

Run every command from the project root, in this order.

```bash
# 1. Data: place the CSV files in data/raw/ (Option A), or run the script (Option B)
python scripts/download_data.py

# 2. Tests
pytest -q
#    If pytest cannot import src on Windows, use:  python -m pytest -q

# 3. Train v2 (word + char features, validation-tuned threshold, three candidates)
python -u -m src.train
#    quick check on a subsample:      python -u -m src.train --sample 20000
#    word features only (v1 style):   python -u -m src.train --no-char

# 4. Error analysis for v2 (requires step 3; does not retrain)
python -u -m src.error_analysis

# 5. Experiment tracking (optional)
mlflow ui          # then open http://127.0.0.1:5000

# 6. API
uvicorn app.api:app --reload      # interactive docs: http://127.0.0.1:8000/docs

# 7. Demo
streamlit run app/streamlit_app.py
```

**Runtime.** A full v2 run on a laptop CPU takes several hours. The character features and the grid search are the main costs, and the grid search runs on a single core (`n_jobs=1`). Plan for at least 2–3 hours, and keep the machine awake. Use `--sample` for a fast check.

**Outputs of step 3:** `models/review_model_v2.joblib`, `models/review_model_v2_meta.json`, `reports/model_card_v2.md`, `models/ingredient_index.joblib` and a log in `logs/`.

**Versions in the app.** The API and the Streamlit demo serve both versions. In Streamlit, the sidebar selector chooses the version. In the API, the optional `version` field of `POST /predict` chooses it, and `GET /versions` lists the available versions. If v2 has not been trained, only v1 is available.

---

## 8. Deployment

- **API:** `uvicorn app.api:app`. Endpoints: `GET /health`, `GET /versions`, `POST /predict` (sentiment of one review, optional `version`), `POST /similar` (products with similar ingredients).
- **Streamlit:** `streamlit run app/streamlit_app.py`. Tabs: review sentiment and ingredient search.
- **Public hosting** (for example Streamlit Community Cloud) needs a GitHub-linked account and the trained model files committed to `models/`. Current deployment status: **not verified in this version**.

---

## 9. Limitations

1. **Single category.** The data covers skincare only. The findings do not transfer to make-up, fragrance or hair products without new data.
2. **Metadata is weak.** Brand and price are not strong predictors in the current feature set, and brand is not used at all. Part of the signal may be missing.
3. **Rating boundary.** Ratings of 3 are assigned to the negative class by the threshold of 4. Such reviews are often mixed, so their label is less reliable than the extremes.
4. **Ingredient similarity uses presence only.** Concentration, order in the list and formulation are ignored.
5. **Bag-of-n-grams models.** Logistic Regression and LinearSVC do not model word order, context, negation beyond short n-grams, or sarcasm. Errors on long mixed reviews (section 4.3) are the clearest symptom.
6. **Informal and short text.** Profanity, typos and very short reviews remain a weak point. Character n-grams help with typos but do not solve context. Specific cases can be checked in `reports/errors_v2_false_positives.csv`.
7. **No text-only or metadata-only ablation yet.** RQ1 and RQ2 are therefore not answered quantitatively.
8. **Threshold tuned on one validation split.** The threshold is a single number chosen on 163,867 reviews. It is stable for this dataset but has not been checked on a different time period.

---

## 10. Future Work

1. Run ablations: text only, and text plus metadata, to answer RQ1 and RQ2 directly.
2. Fine-tune a multilingual transformer (for example a BERT-family model) and compare it with TF-IDF on PR-AUC and F1.
3. Evaluate on a chronological split (train on earlier reviews, test on later ones) to measure performance on future data.
4. Add brand as a feature, with target encoding, and run an ablation to measure its effect.
5. Combine ingredient similarity with sentiment, so recommendations rank similar products by how well they are received, not only by ingredient overlap (RQ3).

---

## 11. Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).