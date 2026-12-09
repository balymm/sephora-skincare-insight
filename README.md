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
- Compare a majority-class baseline with four classifiers on TF-IDF and structured features.
- Guard against overfitting and keep the test set out of every selection decision.
- Expose the model through a REST API and a Streamlit application, with three model versions side by side.

**Research questions**

| # | Question | Answer in this version |
|---|---|---|
| RQ1 | How much of the sentiment signal is carried by the review text alone? | Text alone reaches test PR-AUC 0.9956 and F1 0.9725, the same as text plus metadata (section 4.4). |
| RQ2 | Do skin type and product subcategory add signal beyond the text? | No measurable gain. Text plus metadata gives F1 0.9723 against 0.9725 for text alone (section 4.4). |
| RQ3 | Do products with similar ingredient lists receive similar sentiment? | Only weakly. Ingredient neighbours differ in positive share by 0.104 on average, against 0.120 for random pairs (section 4.4). |

---

## 2. Data

- **Source:** Kaggle, [nadyinky/sephora-products-and-skincare-reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
- **Files:** six CSV files, 122 columns in total. `product_info.csv` (27 columns, including ingredient lists) and five `reviews_*.csv` files (review text, rating, author, date and feedback counts).
- **Size after cleaning:** 1,092,444 reviews. The positive class share is **82.08%**.
- **Target:** `label = 1` if `rating >= 4`, otherwise `label = 0`.
- **Class imbalance:** handled with `class_weight="balanced"` in the linear models and the tree, and evaluated with PR-AUC and F1 rather than accuracy.

### 2.1 Leakage control

Some review columns are only known after a reader has already judged the review. They are excluded from the feature set:

- `is_recommended`: the reviewer's own recommendation, which is almost a copy of the label.
- `helpfulness`: votes that arrive after publication.
- `total_*_feedback_count`: the same kind of post-hoc signal.

`tests/test_pipeline.py` checks that the model input frame does not contain `is_recommended`. The other two fields are excluded by the feature list in `src/features.py` but are not asserted in the tests.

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

| Column | Type | Construction | Versions |
|---|---|---|---|
| `text` | free text | Review title and body concatenated with a space. Missing values become empty strings. | v1, v2, v3 |
| `skin_type` | categorical | Missing values replaced with `unknown` (111,359 reviews after cleaning), then one-hot encoded. | v1, v2, v3 |
| `product_subcategory` | categorical | From `secondary_category` (e.g. Moisturizers, Cleansers, Treatments), missing replaced with `unknown`, then one-hot encoded. | v1, v2, v3 |
| `price_log` | numeric | `log(1 + price_usd)`, because price is strongly right-skewed. Standardised. | v1, v2, v3 |
| `review_words` | numeric | Number of whitespace-separated tokens in the review text. Standardised. | v1, v2, v3 |
| `exclamation_count` | numeric | Number of `!` characters in the title and body. Standardised. | **v3 only** |
| `caps_ratio` | numeric | Share of upper-case letters among all letters in the title and body. Standardised. | **v3 only** |

Why `primary_category` was dropped: it is the same value (`Skincare`) for every row, so it carries no information. `secondary_category` replaces it as the product-type feature.

**Text representation**

| Version | Representation | Parameters |
|---|---|---|
| v1 | Word TF-IDF | unigrams and bigrams, `min_df=3`, `max_features=100,000`, `sublinear_tf=True`, `strip_accents="unicode"` |
| v2, v3 | Word TF-IDF **and** character TF-IDF (`char_wb`) | as v1 for words; characters `ngram_range=(3, 5)`, `min_df=5`, `max_features=100,000` |

Character n-grams are added in v2 because reviews are short, informal and often contain typos, slang and abbreviations. Character n-grams still match "moisturiser" and "moisturizer", or "gooood", where word tokens do not match.

The v1 and v2 pipelines select their own columns by name. `to_model_frame(df, extra=True)` adds the two v3 columns, so the older models keep receiving exactly the frame they were trained on.

### 3.3 Data splitting

- **Stratified** split by `label`, 70 / 15 / 15 (train / validation / test), with `random_state = 42`.
- Approximate sizes: 764,710 train, 163,867 validation, 163,867 test.
- The same `make_splits` function is used by training, error analysis and the extra analysis, so the test set is identical across steps.

### 3.4 Models and hyperparameter search (`src/train.py`)

| Candidate | Estimator | Search grid | Notes | Versions |
|---|---|---|---|---|
| Baseline | `DummyClassifier(strategy="most_frequent")` | none | Reference point. Its PR-AUC equals the positive share (0.82). | v1, v2, v3 |
| Logistic Regression | `LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)` | `C` in {0.5, 1.0, 4.0} | Probability output. | v1, v2, v3 |
| Linear SVM | `LinearSVC(class_weight="balanced", max_iter=5000)` | `C` in {0.1, 0.5, 1.0} | Decision-function output. | v1, v2, v3 |
| SGD (modified Huber) | `SGDClassifier` | none | Weakest candidate in v1 (validation F1 0.9559). Removed in v2 to save training time. | v1 only |
| Complement Naive Bayes | `ComplementNB`, word TF-IDF only | `alpha` in {0.1, 0.5, 1.0} | Needs non-negative inputs, so it has no scaled numeric features. | v3 |
| Decision tree | `DecisionTreeClassifier(class_weight="balanced")` | `max_depth` in {6, 10} | Structured features only (categories and numeric), no text. An interpretable contrast. | v3 |

- Hyperparameters are chosen with **`GridSearchCV`, 3 folds, scoring = average precision (PR-AUC)**, run **on the training split only**. The validation split is not used for the grid.
- Candidates are compared on the **validation split**. The test split is not used to choose anything.

### 3.5 Model selection

Among the fitted candidates, the model with the highest **validation PR-AUC** is selected. PR-AUC is used because the classes are imbalanced: a model that always predicts "positive" already reaches 82% accuracy, while PR-AUC is measured against the positive-class baseline.

### 3.6 Decision threshold (v2, v3)

Default thresholds are poor for this data:

- Logistic Regression predicts "positive" at probability 0.5, which is tuned for balanced classes. With 82% positives, a lower threshold recovers more negatives at little cost.
- LinearSVC uses decision value 0, which has the same issue.

In v2 and v3 the threshold is chosen on the **validation split** to maximise F1, using `precision_recall_curve`. The test split is never used to choose it. The threshold is stored in the model's metadata file and applied by the API and the demo.

Threshold selection is **post-training processing**: model weights are not changed. Retraining with different features, as in the character n-gram addition, is treated as tuning and produces a new model version.

### 3.7 Evaluation

- Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix of the selected model.
- Overfitting check: the gap between train and validation PR-AUC (`train − validation`) is logged for every candidate. A small gap indicates no meaningful overfitting. The largest gap in v3 is 0.0066 (decision tree), the selected model's gap is 0.0031.
- The **test split is evaluated once**, for the selected model, after all selection is complete.
- Error analysis (`src/error_analysis.py`) recomputes the test predictions of the saved model without retraining. It groups errors by review length, skin type and product subcategory, and writes the false positives and false negatives to CSV.
- Extra analysis (`scripts/extra_analysis.py`) adds exploratory analysis, statistical tests (ANOVA, Kruskal–Wallis), outlier counts, PCA on the numeric features, chi-square ranking of word n-grams, the confusion matrix and the largest coefficients of the saved model. Figures go to `reports/figures/`.

### 3.8 Versioning and reproducibility

- **v1:** word TF-IDF, default threshold, four candidates including SGD. Artefacts: `models/review_model.joblib`, `models/review_model_meta.json`.
- **v2:** word plus character TF-IDF, validation-tuned threshold, three candidates. Artefacts: `models/review_model_v2.joblib`, `models/review_model_v2_meta.json`, `reports/model_card_v2.md`.
- **v3 (current):** the v2 candidates plus Complement Naive Bayes and a decision tree, and two new features. Artefacts: `models/review_model_v3.joblib`, `models/review_model_v3_meta.json`, `reports/model_card_v3.md`.
- Each training run writes a timestamped log to `logs/train_<version>_<timestamp>.log`.
- The metadata records the git commit of the code that produced the model (`code_commit`, with `+dirty` if the working tree had uncommitted changes), the features, the threshold rule and the log file name.
- MLflow experiment `sephora-review-sentiment`: each run is tagged `model_version`, and the earlier versions' test metrics are logged as a reference.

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

**Selected model on the test split (threshold 0.2613):** accuracy 0.9561, precision 0.9719, recall 0.9746, **F1 0.9733**, ROC-AUC 0.9832, **PR-AUC 0.9958**. With the default threshold of 0.5: F1 0.9675, precision 0.9840, recall 0.9514.

### 4.3 Version v3 (full data, four candidates besides the baseline)

Source: `logs/train_v3_<timestamp>.log`, `models/review_model_v3_meta.json`, `reports/model_card_v3.md`.

**Candidates (validation split)**

| Model | Validation PR-AUC | Validation F1 (tuned threshold) | Tuned threshold | Train–validation gap (PR-AUC) |
|---|---|---|---|---|
| Baseline (majority) | 0.8208 | 0.9016 | 0.500 | 0.0000 |
| **Logistic regression** | **0.9958** | **0.9728** | 0.2505 | 0.0031 |
| Linear SVM | 0.9957 | 0.9727 | −0.3461 | 0.0022 |
| Complement Naive Bayes | 0.9935 | 0.9656 | 0.2078 | 0.0011 |
| Decision tree (structured only) | 0.9175 | 0.9016 | 0.000 | 0.0066 |

**Selected model on the test split (threshold 0.2505):** accuracy 0.9560, precision 0.9710, recall 0.9755, **F1 0.9732**, ROC-AUC 0.9832, **PR-AUC 0.9958**. With the default threshold of 0.5: F1 0.9674, precision 0.9840, recall 0.9513.

**Comparison of versions on the test split**

| Version | PR-AUC | F1 | Features | Threshold |
|---|---|---|---|---|
| v1 (logreg) | 0.9956 | 0.9659 | word TF-IDF | 0.5 |
| v2 (logreg) | 0.9958 | 0.9733 | word + char TF-IDF | 0.2613, tuned on validation |
| v3 (logreg) | 0.9958 | 0.9732 | word + char TF-IDF, two new numeric features | 0.2505, tuned on validation |

The PR-AUC gain from v1 to v2 is +0.0002, which is within the range one might expect from a different random sample. The F1 gain (+0.0074) comes mostly from the threshold change. Version 3 adds two models and two features without changing test performance beyond noise. The simpler linear model stays the best choice for this task.

### 4.4 Research questions (ablations)

Ablations use word TF-IDF and logistic regression with `C = 4` on the same split, so the rows are directly comparable (`scripts/ablation_rq.py`, outputs `reports/rq_results.json` and `reports/rq_results.md`).

| Model | Features | Test PR-AUC | Test F1 |
|---|---|---|---|
| Text only | review text | 0.9956 | 0.9725 |
| Metadata only | skin type, subcategory, price, length | 0.8344 | 0.9016 |
| Text + metadata | all features | 0.9956 | 0.9723 |

- **RQ1.** The review text alone carries almost all of the sentiment signal in this data.
- **RQ2.** Metadata alone reaches PR-AUC 0.8344, only slightly above the baseline. Adding it to the text changes PR-AUC by +0.0000 and F1 by −0.0001, so skin type, subcategory and price add no measurable information beyond the text.
- **RQ3.** Among 1,748 products with at least 30 reviews, the five nearest ingredient neighbours differ in positive share by 0.104 on average, against 0.120 for random pairs. The Spearman correlation between ingredient similarity and the gap in sentiment is −0.008 over 1,259,457 pairs. The p-value (≈ 1.8·10⁻²⁰) is significant only because of the number of pairs, and the effect size is practically zero. Ingredient similarity does not predict sentiment similarity in this dataset.

### 4.5 Exploratory analysis

Source: `reports/extra_analysis.md`, `reports/extra_analysis.json`, figures in `reports/figures/`.

- **Summary statistics.** Review length has a median of 52 words, a mean of 63 and a maximum of 1,218. Price has a median of $39, a mean of $49 and a maximum of $1,900.
- **Outliers (IQR rule).** 4.9% of reviews fall outside the fences for length, 4.2% for price, 3.3% for exclamation counts and 6.8% for the upper-case ratio. They are kept, and price is log-transformed.
- **Correlations (Spearman, with the label).** Exclamation count 0.29, upper-case ratio 0.06, price 0.03, review length −0.004.
- **Tests.** One-way ANOVA of log price by subcategory gives η² = 0.22. For review length the effect is η² = 0.006. The Kruskal–Wallis tests agree. On a log scale, review length differs slightly between positive and negative reviews (ANOVA p ≈ 2·10⁻⁷).
- **Positive share by subcategory.** Sunscreen 77.7%, Self Tanners 75.5%, Eye Care 79.1% are lowest. Masks 83.5% and Cleansers 83.2% are highest. By skin type the share is between 81% and 83%.

Five main conclusions: (1) 82% of reviews are positive, so accuracy alone is misleading; (2) exclamation marks are the numeric feature most related to sentiment; (3) review length is almost unrelated to sentiment, but matters for error rate; (4) price varies strongly by subcategory but hardly with sentiment; (5) skin type barely changes sentiment.

### 4.6 Feature engineering and selection

- **New features (v3):** exclamation count and upper-case ratio.
- **Chi-square on word n-grams:** 14,705 of 100,000 features have p < 0.01. The most associated terms include "not worth", "not for", "wanted to", "broke", "to love" and "disappointed". No n-gram was removed, because L2 regularisation already shrinks weak features and a univariate test could remove useful negations.
- **PCA on the four numeric features:** the components explain 30.0%, 27.8%, 23.8% and 18.5% of the variance, so no direction dominates. PCA was not applied to the sparse text or to the final model inputs.
- **Retained:** the text, both categorical columns and the four numeric features. **Removed:** `primary_category` (constant), and the leakage fields listed in 2.1.

### 4.7 Error analysis (test split, 163,867 reviews)

Source: `reports/error_summary_v2.json`, `reports/error_summary_v3.json`, and the CSV files of misclassified reviews for each version.

| | v2 | v3 |
|---|---|---|
| Error rate | 4.39% | 4.40% |
| False positives | 3,784 | 3,916 |
| False negatives | 3,417 | 3,301 |

- **By review length (words):** the error rate rises with length, with the same pattern in both versions.

| Length | Reviews | v2 error rate |
|---|---|---|
| 1–5 | 324 | 1.85% |
| 6–20 | 15,438 | 3.85% |
| 21–50 | 62,973 | 3.98% |
| 51+ | 85,132 | 4.81% |

Short reviews are easier, but there are few of them. Long reviews mix praise and complaints, which a linear model over n-grams handles poorly.

- **By product subcategory (v2, largest groups):** Self Tanners 5.90%, Value & Gift Sets 5.76%, Eye Care 5.57%, Sunscreen 5.20% have the highest error rates. Masks (3.51%) and Mini Size (3.58%) have the lowest.
- **By skin type:** the error rate is almost flat (4.18%–4.46%), so skin type is not a source of systematic error.
- **Confusion matrix (v3, test):** true negatives 25,446, false positives 3,916, false negatives 3,301, true positives 131,204.

### 4.8 What the selected model uses

Largest positive coefficients of the v3 logistic regression: "four stars" (14.3), "not disappointed" (13.5), "love this" (11.5), "love it" (10.8), "not greasy" (10.1). Largest negative coefficients: "not worth" (−20.5), "to love" (−18.5), "three stars" (−16.6), "not impressed" (−13.3), "two stars" (−12.8).

Two patterns need care. Reviewers often write their star rating in the text, so the model partly reads the stated rating. Negation is only partly handled: "be disappointed" and "not disappointed" are both strongly positive.

---

## 5. Project Structure

```
final-project/
├── README.md                # this file
├── report/CONTRIBUTIONS.md  # contribution of each team member
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/                 # Kaggle CSV files (not committed)
├── models/                  # trained models and ingredient index (committed for the demo)
│   ├── review_model.joblib, review_model_meta.json          # v1
│   ├── review_model_v2.joblib, review_model_v2_meta.json    # v2
│   ├── review_model_v3.joblib, review_model_v3_meta.json    # v3 (current)
│   └── ingredient_index.joblib
├── logs/
│   ├── train_full.log                 # v1 training output
│   ├── train_v2_<timestamp>.log       # one file per v2 run
│   └── train_v3_<timestamp>.log       # one file per v3 run
├── reports/
│   ├── model_card_v2.md, model_card_v3.md
│   ├── error_summary_v2.json, error_summary_v3.json
│   ├── errors_v2_*.csv, errors_v3_*.csv
│   ├── rq_results.json, rq_results.md           # research question ablations
│   ├── extra_analysis.json, extra_analysis.md   # EDA, tests, PCA, chi-square, coefficients
│   └── figures/                                 # plots used in the report and the presentation
├── scripts/
│   ├── download_data.py     # dataset download via kagglehub
│   ├── ablation_rq.py       # RQ1–RQ3 ablations
│   └── extra_analysis.py    # EDA, statistical tests, PCA, chi-square, v3 diagnostics
├── src/
│   ├── config.py            # paths, model versions and the model registry
│   ├── data.py              # loading, cleaning, joining
│   ├── features.py          # feature construction and preprocessing
│   ├── train.py             # training, model selection, threshold, MLflow, model card
│   ├── predict.py           # inference for the API and the demo
│   ├── error_analysis.py    # error breakdown on the test split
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
python -m pytest -q

# 3. Train v3 (current: word + char features, four candidates besides the baseline,
#    validation-tuned threshold). Full data takes several hours on a laptop.
python -u -m src.train
#    quick check on a subsample: python -u -m src.train --sample 20000

# 4. Error analysis for the current model (requires step 3; does not retrain)
python -u -m src.error_analysis

# 5. Extra analysis: EDA, statistical tests, PCA, chi-square, model diagnostics and figures
python -u -m scripts.extra_analysis

# 6. Research question ablations (optional, independent of the models above)
python -u -m scripts.ablation_rq

# 7. Experiment tracking (optional)
mlflow ui          # then open http://127.0.0.1:5000

# 8. API
uvicorn app.api:app --reload      # interactive docs: http://127.0.0.1:8000/docs

# 9. Demo
streamlit run app/streamlit_app.py
```

**Runtime.** A full v3 run on a laptop CPU takes several hours. The character features, the grid search (`n_jobs=1`) and the decision-tree grid are the main costs. Keep the machine awake during step 3, and use `--sample` for a fast check.

**Outputs of step 3:** `models/review_model_v3.joblib`, `models/review_model_v3_meta.json`, `reports/model_card_v3.md`, `models/ingredient_index.joblib` and a log in `logs/`.

**Versions in the app.** The API and the Streamlit demo serve all three versions. In Streamlit, the sidebar selector chooses the version. In the API, the optional `version` field of `POST /predict` chooses it, and `GET /versions` lists the available versions. The newest trained version is the default. Versions that have not been trained are not listed.

---

## 8. Deployment

- **API:** `uvicorn app.api:app`. Endpoints: `GET /health`, `GET /versions`, `POST /predict` (sentiment of one review, optional `version`), `POST /similar` (products with similar ingredients, from an ingredient list and `k`).
- **Streamlit:** `streamlit run app/streamlit_app.py`. Tabs: review sentiment and ingredient search.
- **Public hosting:** the Streamlit demo runs on Streamlit Community Cloud from the repository. It needs the trained model files committed to `models/`.

---

## 9. Limitations

1. **Single category.** The data covers skincare only. The findings do not transfer to make-up, fragrance or hair products without new data.
2. **Metadata adds nothing on top of the text.** Brand is not modelled, and price and skin type give no measurable gain in the ablations (section 4.4). Part of the signal may be missing from the data.
3. **Rating boundary.** Ratings of 3 are assigned to the negative class by the threshold of 4. Such reviews are often mixed, so their label is less reliable than the extremes.
4. **Ingredient similarity uses presence only.** Concentration, order in the list and formulation are ignored.
5. **Bag-of-n-grams models.** The linear models and the naive Bayes model do not model word order, context, negation beyond short n-grams, or sarcasm. Errors on long mixed reviews (section 4.7) are the clearest symptom.
6. **Negation and stated ratings.** Phrases such as "hard to love" or "won't be disappointed" are read incorrectly, and reviews that state a star rating in the text make the model partly rely on that number.
7. **Informal and short text.** Profanity, typos and very short reviews remain a weak point. Character n-grams help with typos but do not solve context. Specific cases can be checked in the error CSV files.
8. **Threshold tuned on one validation split.** The threshold is a single number chosen on 163,867 reviews. It is stable for this dataset but has not been checked on a different time period.

---

## 10. Future Work

1. Fine-tune a multilingual transformer (for example a BERT-family model) and compare it with TF-IDF on PR-AUC and F1.
2. Evaluate on a chronological split (train on earlier reviews, test on later ones) to measure performance on future data.
3. Add brand as a feature, with target encoding, and run an ablation to measure its effect.
4. Combine ingredient similarity with sentiment, so recommendations rank similar products by how well they are received, not only by ingredient overlap (RQ3).
5. Handle negation explicitly, for example with negation-scope features, and measure the effect on the errors listed in section 4.7.

---

## 11. Contributions

See [CONTRIBUTIONS.md](report/CONTRIBUTIONS.md).
