# Skincare Insight: Sentiment of Sephora Reviews and Ingredient-Based Product Similarity

**Course:** Data Mining, KBTU. **Task type:** Text Mining and NLP.
**Team:** Sekenova Balym (23B031433), Utemuratova Zhaniya, Yermek Daryn

*Draft. Check the course template, the required language and the rules on AI-tool use before submitting. Team members must read and confirm their own sections.*

---

## Abstract

We build two text-mining components on the Kaggle dataset *Sephora products and skincare reviews*. The first is a sentiment classifier that predicts whether a review is positive (rating 4–5) or negative (rating 1–3). The second is a content-based recommender that finds products with similar ingredient lists. On 1,092,444 cleaned reviews, a logistic regression over word and character TF-IDF features reaches a test PR-AUC of 0.9958 and an F1 of 0.9733, using a decision threshold tuned on the validation split. A majority-class baseline reaches PR-AUC 0.8208. Ablations show that the review text carries almost all of the sentiment signal: product metadata adds nothing on top of the text. Products with similar ingredients have only marginally more similar sentiment than random pairs. The results are served through a FastAPI service and a Streamlit demo that expose both model versions.

---

## 1. Introduction

Cosmetics shoppers rely on online reviews, but the volume and informal style of reviews make them hard to use. Two questions follow naturally. Can a model read a review and say whether the reviewer was satisfied? And can a shopper find products that are chemically similar to one they like? We address both with classical text-mining methods that are fast, interpretable and reproducible on a laptop.

The project asks three research questions:

- **RQ1.** How much sentiment signal is carried by the review text alone?
- **RQ2.** Do skin type, product subcategory and price add signal beyond the text?
- **RQ3.** Do products with similar ingredient lists receive similar sentiment?

## 2. Data

The dataset contains product metadata (`product_info.csv`, including ingredient lists) and reviews split across several `reviews_*.csv` files. The product table covers 8,494 products, of which 2,351 are skincare; the review table is dominated by skincare products, so all conclusions in this report apply to skincare only.

**Cleaning.** We drop duplicate reviews (same product, author, timestamp and text), rows with missing or invalid ratings, and rows with empty text. We then keep only the columns needed for modelling, which keeps memory use within a laptop budget. Word counts are computed with a regular expression rather than by building token lists, because the naive approach ran out of memory on the full data. After cleaning, 1,092,444 reviews remain, and 82.08% of them are positive.

**Target.** `label = 1` if `rating >= 4`, otherwise `0`. The classes are imbalanced, so we evaluate with PR-AUC and F1 and use balanced class weights.

**Leakage.** Three review fields are known only after a reader has judged the review: `is_recommended`, `helpfulness` and the `total_*_feedback_count` fields. They are excluded from the features, because using them would leak the label.

## 3. Methods

### 3.1 Features

| Input | Representation |
|---|---|
| Review title and text | word TF-IDF, unigrams and bigrams, `min_df=3`, at most 100,000 features, sublinear term frequency |
| Review title and text (v2 only) | character TF-IDF, `char_wb` 3–5-grams, `min_df=5`, at most 100,000 features |
| Skin type | one-hot encoding, missing values set to `unknown` |
| Product subcategory | one-hot encoding, taken from `secondary_category` |
| Price | `log(1 + price)`, standardised |
| Review length | number of tokens, standardised |

The product's `primary_category` is constant (every row is Skincare) and is therefore not used.

### 3.2 Splitting and model selection

We use a stratified 70 / 15 / 15 split with a fixed random seed. The training split is used to fit models and to choose the regularisation parameter `C` by three-fold cross-validation on average precision. The validation split selects the best candidate and tunes the decision threshold. The test split is evaluated once, at the end.

Candidates:

- **Baseline:** majority class.
- **Logistic regression** (`liblinear`, balanced weights), `C` in {0.5, 1, 4}.
- **Linear SVM** (balanced weights), `C` in {0.1, 0.5, 1}.
- **SGD classifier** with modified Huber loss (version 1 only; it was the weakest model and was dropped in version 2).

### 3.3 Decision threshold

With 82% positives, the default decision rule is too strict for recall. In version 2 the threshold is chosen on the validation split to maximise F1. This is post-training processing: the model weights do not change. The threshold is stored in the model metadata and used by the API and the demo.

### 3.4 Versions

- **v1:** word TF-IDF, default threshold, four candidates.
- **v2:** word plus character TF-IDF, validation-tuned threshold, three candidates. Each v2 run writes a timestamped log and a model card that records the code commit, the features and the selected threshold.

### 3.5 Recommender

Ingredient lists are stored as Python list literals in the source data, so we parse them with `ast.literal_eval`, lowercase them and vectorise each product with TF-IDF over ingredient tokens. Rows are L2-normalised, so the dot product equals cosine similarity. Given an ingredient list, the system returns the top-k products by similarity.

## 4. Results

### 4.1 Model comparison

Version 1, trained on all reviews with the default threshold:

| Model | Validation PR-AUC | Validation F1 | Train–validation gap (PR-AUC) |
|---|---|---|---|
| Baseline (majority) | 0.8208 | 0.9016 | 0.0000 |
| Logistic regression | **0.9956** | **0.9661** | 0.0029 |
| Linear SVM | 0.9955 | 0.9645 | 0.0021 |
| SGD (modified Huber) | 0.9941 | 0.9559 | 0.0028 |

Version 2, word plus character features, threshold tuned on validation:

| Model | Validation PR-AUC | F1 at default threshold | F1 at tuned threshold | Tuned threshold | Train–validation gap |
|---|---|---|---|---|---|
| Baseline (majority) | 0.8208 | 0.9016 | 0.9016 | 0.500 | 0.0000 |
| **Logistic regression** | **0.9957** | 0.9669 | **0.9728** | 0.2613 | 0.0031 |
| Linear SVM | 0.9957 | 0.9652 | 0.9728 | −0.3407 | 0.0022 |

Logistic regression and linear SVM are tied on validation PR-AUC to four decimal places. We keep logistic regression because it was also the version 1 model, which makes the comparison like-for-like. The train–validation gap is below 0.004 for every model, so there is no meaningful overfitting.

### 4.2 Test performance

| Version | Test PR-AUC | Test F1 | Test precision | Test recall | Test ROC-AUC | Threshold |
|---|---|---|---|---|---|---|
| v1 (logistic regression) | 0.9956 | 0.9659 | 0.9837 | 0.9488 | 0.9825 | 0.5 |
| v2 (logistic regression), default threshold | 0.9958 | 0.9675 | 0.9840 | 0.9514 | 0.9832 | 0.5 |
| v2 (logistic regression), tuned threshold | 0.9958 | **0.9733** | 0.9719 | 0.9746 | 0.9832 | 0.2613 |

The test set contains 163,867 reviews. Version 2 improves F1 from 0.9659 to 0.9733. Most of this gain comes from the threshold: with the default threshold, v2 reaches only 0.9675. The PR-AUC gain is +0.0002, which is within the noise one expects from a different sample, so we describe the improvement as modest.

### 4.3 Error analysis (version 2, test split)

The overall error rate is 4.39%, with 3,784 false positives and 3,417 false negatives.

| Review length (words) | Reviews | Error rate |
|---|---|---|
| 1–5 | 324 | 1.85% |
| 6–20 | 15,438 | 3.85% |
| 21–50 | 62,973 | 3.98% |
| 51+ | 85,132 | 4.81% |

Errors rise with review length. Long reviews often mix praise and complaints, and a model built on n-grams handles such mixtures poorly.

By product subcategory, the highest error rates are for Self Tanners (5.90%), Value & Gift Sets (5.76%), Eye Care (5.57%) and Sunscreen (5.20%). The lowest are Masks (3.51%) and Mini Size (3.58%). By skin type, the error rate is almost flat (4.18–4.46%), so skin type is not a systematic source of error.

Misclassified examples are saved in `reports/errors_v2_false_positives.csv` and `reports/errors_v2_false_negatives.csv` for manual review.

### 4.4 Research questions

Ablations use word TF-IDF and logistic regression with `C = 4` on the same split, so they are directly comparable.

| Model | Features | Test PR-AUC | Test F1 |
|---|---|---|---|
| Text only | review text | 0.9956 | 0.9725 |
| Metadata only | skin type, subcategory, price, length | 0.8344 | 0.9016 |
| Text + metadata | all features | 0.9956 | 0.9723 |

**RQ1.** The review text alone reaches PR-AUC 0.9956, which is the same as text with metadata. The text carries almost all the sentiment signal in this data.

**RQ2.** Metadata alone reaches PR-AUC 0.8344, only slightly above the baseline of 0.8208. Adding metadata to the text changes PR-AUC by +0.0000 and F1 by −0.0001. Skin type, product subcategory and price do not add information beyond the text.

**RQ3.** We used 1,748 products with at least 30 reviews each. For each product we took the share of positive reviews and compared the five nearest neighbours by ingredient similarity with five random products. The mean absolute gap in positive share is 0.104 for ingredient neighbours and 0.120 for random pairs. The Spearman correlation between ingredient similarity and the sentiment gap over 1.26 million pairs is −0.008. The correlation is statistically significant because of the large number of pairs (p = 1.8·10⁻²⁰), but its size is practically zero. Ingredient similarity does not predict sentiment similarity in this dataset.

## 5. Discussion

The results point to two conclusions. First, sentiment in these reviews is expressed in the text, and the text is well captured by a linear model over TF-IDF features. Increasing model complexity or adding metadata gives little. Second, the value of the recommender lies in ingredient overlap, not in predicting how a product will be received. A shopper who wants a product similar to a favourite will find one, but the similar product may be received very differently.

The threshold is the most practical improvement in version 2. Because the data are 82% positive, the default rule trades away recall. Tuning the threshold on validation raised F1 without touching the model.

## 6. Limitations

- **Single category.** The dataset covers skincare only. The conclusions do not transfer to make-up, fragrance or hair products without new data.
- **Bag-of-n-grams models.** Logistic regression and linear SVM do not model word order, negation beyond short n-grams or sarcasm. The error rise with review length is the clearest symptom.
- **Informal and short text.** Profanity, typos and slang are only partly handled by character n-grams.
- **Rating boundary.** Ratings of 3 are assigned to the negative class by the threshold of 4. Such reviews are often mixed, so their labels are less reliable.
- **Ingredient similarity uses presence only.** It ignores concentration, order in the list and formulation.
- **Brand is not modelled.** Brand may explain part of the sentiment, and its absence may hide signal.
- **Threshold validity.** The threshold was tuned on one validation split. It has not been checked on a different time period.
- **Deployment.** The Streamlit demo is hosted on Streamlit Community Cloud and runs from the repository. It depends on the trained model files being committed to the repository.

## 7. Future work

1. Compare with a fine-tuned multilingual transformer on PR-AUC and F1.
2. Evaluate on a chronological split to measure performance on future reviews.
3. Add brand as a feature with target encoding, and measure its effect.
4. Rank recommendations by a combination of ingredient similarity and sentiment, rather than by ingredients alone.

## 8. Reproducibility

The repository contains the full pipeline: data cleaning, feature construction, training with cross-validation, threshold selection, error analysis, the recommender, tests, the FastAPI service and the Streamlit demo. Raw data are not stored in the repository and must be downloaded from Kaggle. The commands are listed in the README. Each trained version records its code commit and data size in its metadata, and the training logs are kept in `logs/`.

## 9. Contributions

Each team member explains their own contribution at the defense. All commits to the repository were made from Sekenova Balym's account, so the Git history does not show who wrote which part. The actual split of work is described below.

| Member | Role | Main files and sections |
|---|---|---|
| Utemuratova Zhaniya | Baseline (version 1) | `src/data.py`, `src/features.py`, `src/train.py` (v1), Sections 2, 3.1 and 4.1 (version 1) |
| Sekenova Balym (23B031433) | Version 2, analysis, architecture and GitHub | `src/train.py` (v2), `src/error_analysis.py`, `scripts/ablation_rq.py`, `src/recommend.py`, `src/config.py`, `tests/`, `ARCHITECTURE.md`, `reports/`, Sections 3.3-3.5, 4.1-4.4 and 5 |
| Yermek Daryn | Demo, deployment and full training runs | `app/streamlit_app.py`, `app/api.py`, `src/predict.py`, `logs/`, `models/`, Section 8 |

**Utemuratova Zhaniya** built the baseline. She chose the Sephora dataset and wrote the loading and cleaning code, including the memory-saving column selection, deduplication, label creation and the product join. She found that `primary_category` is constant and replaced it with `secondary_category`. She built the features (word TF-IDF, one-hot encoding, log price, review length) and excluded the leakage fields. She wrote the first training pipeline: the stratified split, the candidate models, the `GridSearchCV` tuning and the model selection by validation PR-AUC. This produced the version 1 result (test PR-AUC 0.9956, F1 0.9659).

**Sekenova Balym** developed version 2 and the analysis. She added character n-grams, the validation-tuned threshold, the model card and the run logging, which gave test PR-AUC 0.9958 and F1 0.9733. She wrote the error analysis (4.39% test error, broken down by review length, subcategory and skin type) and the ablation script that answers RQ1-RQ3. She built the ingredient recommender and the seven tests, and designed the project architecture, including the model version registry and a single preprocessing definition shared by training and inference. She maintained the GitHub repository (all commits, merging the team's work, resolving version conflicts) and wrote the README and the draft of this report.

**Yermek Daryn** built the serving layer and ran the training. He created the Streamlit demo with its two tabs, the model version selector and the v1 vs v2 comparison, and set up the FastAPI service (`/health`, `/versions`, `/predict`, `/similar`). He deployed the app to Streamlit Cloud and fixed two deployment errors: the missing `available_versions` function in the cloud copy of `predict.py`, and the `KeyError: 'primary_category'` caused by mismatched versions of `features.py` and `predict.py`. He ran the full training of both versions on his own machine; the logs and saved models come from these runs.

Key decisions were made jointly: the choice of task and dataset, the design of version 2, and the interpretation of the results.

---

## Appendix: Reproducing the tables

| Table | Source file |
|---|---|
| Version 1 training results | `logs/train_full.log`, `models/review_model_meta.json` |
| Version 2 training results | `logs/train_v2_*.log`, `models/review_model_v2_meta.json` |
| Version 2 model card | `reports/model_card_v2.md` |
| Error analysis | `reports/error_summary_v2.json`, `reports/errors_v2_*.csv` |
| Research question ablations | `reports/rq_results.md`, `reports/rq_results.json` |
