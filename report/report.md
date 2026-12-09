# Skincare Insight: Sentiment of Sephora Reviews and Ingredient-Based Product Similarity

**Course:** Data Mining, KBTU. **Task type:** Text Mining and NLP.
**Team:** Sekenova Balym (23B031433), Utemuratova Zhaniya, Yermek Daryn

*Draft. Check the course template, the required language and the rules on AI-tool use before submitting. Team members must read and confirm their own sections.*

---

## Abstract

We build two text-mining components on the Kaggle dataset *Sephora products and skincare reviews*. The first is a sentiment classifier that predicts whether a review is positive (rating 4–5) or negative (rating 1–3). The second is a content-based recommender that finds products with similar ingredient lists. On 1,092,444 cleaned reviews, four candidate models are compared (logistic regression, linear SVM, Complement Naive Bayes and a decision tree). Logistic regression over word and character TF-IDF features is selected again, with a test PR-AUC of 0.9958 and an F1 of 0.9732 (version 3) using a decision threshold tuned on the validation split. A majority-class baseline reaches PR-AUC 0.8208. Ablations show that the review text carries almost all of the sentiment signal: product metadata adds nothing on top of the text. Products with similar ingredients have only marginally more similar sentiment than random pairs. The results are served through a FastAPI service and a Streamlit demo that expose both model versions.

---

## 1. Introduction

Cosmetics shoppers rely on online reviews, but the volume and informal style of reviews make them hard to use. Two questions follow naturally. Can a model read a review and say whether the reviewer was satisfied? And can a shopper find products that are chemically similar to one they like? We address both with classical text-mining methods that are fast, interpretable and reproducible on a laptop.

The project asks three research questions:

- **RQ1.** How much sentiment signal is carried by the review text alone?
- **RQ2.** Do skin type, product subcategory and price add signal beyond the text?
- **RQ3.** Do products with similar ingredient lists receive similar sentiment?

## 2. Data

Source: Kaggle, [nadyinky/sephora-products-and-skincare-reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). The dataset has six files and 122 columns in total. `product_info.csv` has 27 columns and includes the ingredient lists. The reviews are split across five `reviews_*.csv` files. The product table covers 8,494 products, of which 2,351 are skincare; the review table is dominated by skincare products, so all conclusions in this report apply to skincare only.

**Cleaning.** We drop duplicate reviews (same product, author, timestamp and text), rows with missing or invalid ratings, and rows with empty text. We then keep only the columns needed for modelling, which keeps memory use within a laptop budget. Word counts are computed with a regular expression rather than by building token lists, because the naive approach ran out of memory on the full data. After cleaning, 1,092,444 reviews remain, and 82.08% of them are positive.

**Target.** `label = 1` if `rating >= 4`, otherwise `0`. The classes are imbalanced, so we evaluate with PR-AUC and F1 and use balanced class weights.

**Leakage.** Three review fields are known only after a reader has judged the review: `is_recommended`, `helpfulness` and the `total_*_feedback_count` fields. They are excluded from the features, because using them would leak the label.

**Missing values and class distribution.** After cleaning, `skin_type` is missing for 111,359 reviews (10.2%). We keep these rows and encode the value as `unknown`. Product subcategory, price and title have no missing values after the join. The positive class is 82.08%.

**Outliers.** We use the interquartile-range rule. Review length has 4.9% of reviews outside the fences, price 4.2%, exclamation counts 3.3% and the upper-case ratio 6.8%. We keep these values, because long and emphatic reviews carry the most opinion, and the price is log-transformed so that a few very expensive products do not dominate.

**Feature types.** Text (one column, the review title and body); two categorical columns (skin type, subcategory); two numeric columns from the raw data (price, review length), plus two numeric features created in version 3.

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
| Exclamation count (v3 only) | number of `!` characters, standardised |
| Upper-case ratio (v3 only) | share of upper-case letters among all letters, standardised |

The product's `primary_category` is constant (every row is Skincare) and is therefore not used.

### 3.2 Splitting and model selection

We use a stratified 70 / 15 / 15 split with a fixed random seed. The training split is used to fit models and to choose the regularisation parameter `C` by three-fold cross-validation on average precision. The validation split selects the best candidate and tunes the decision threshold. The test split is evaluated once, at the end.

Candidates:

- **Baseline:** majority class.
- **Logistic regression** (`liblinear`, balanced weights), `C` in {0.5, 1, 4}.
- **Linear SVM** (balanced weights), `C` in {0.1, 0.5, 1}.
- **SGD classifier** with modified Huber loss (version 1 only; it was the weakest model and was dropped in version 2).
- **Version 3 adds two models.** Complement Naive Bayes on word TF-IDF only (`alpha` in {0.1, 0.5, 1}), because multinomial-type models need non-negative inputs. A decision tree on the categorical and numeric features only (`max_depth` in {6, 10}, balanced weights), which is an interpretable contrast to the text models.

### 3.3 Decision threshold

With 82% positives, the default decision rule is too strict for recall. In version 2 the threshold is chosen on the validation split to maximise F1. This is post-training processing: the model weights do not change. The threshold is stored in the model metadata and used by the API and the demo.

### 3.4 Versions

- **v1:** word TF-IDF, default threshold, four candidates.
- **v2:** word plus character TF-IDF, validation-tuned threshold, three candidates. Each v2 run writes a timestamped log and a model card that records the code commit, the features and the selected threshold.
- **v3:** the v2 candidates plus Complement Naive Bayes and the decision tree, and two new features (exclamation count and upper-case ratio). Selection by validation PR-AUC, as before. The v1 and v2 models are kept and can still be served.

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

Version 3, with the two new models and two new features:

| Model | Validation PR-AUC | Validation F1 (tuned threshold) | Tuned threshold | Train–validation gap |
|---|---|---|---|---|
| Baseline (majority) | 0.8208 | 0.9016 | 0.500 | 0.0000 |
| **Logistic regression** | **0.9958** | **0.9728** | 0.2505 | 0.0031 |
| Linear SVM | 0.9957 | 0.9727 | −0.3461 | 0.0022 |
| Complement Naive Bayes | 0.9935 | 0.9656 | 0.2078 | 0.0011 |
| Decision tree (structured features only) | 0.9175 | 0.9016 | 0.000 | 0.0066 |

The decision tree uses no text and is clearly weaker, so the text models dominate. Logistic regression and linear SVM are still tied on validation PR-AUC to four decimal places. We keep logistic regression because it was also the version 1 model, which makes the comparison like-for-like. The train–validation gap is below 0.004 for every model, so there is no meaningful overfitting.

### 4.2 Test performance

| Version | Test PR-AUC | Test F1 | Test precision | Test recall | Test ROC-AUC | Threshold |
|---|---|---|---|---|---|---|
| v1 (logistic regression) | 0.9956 | 0.9659 | 0.9837 | 0.9488 | 0.9825 | 0.5 |
| v2 (logistic regression), default threshold | 0.9958 | 0.9675 | 0.9840 | 0.9514 | 0.9832 | 0.5 |
| v2 (logistic regression), tuned threshold | 0.9958 | **0.9733** | 0.9719 | 0.9746 | 0.9832 | 0.2613 |
| v3 (logistic regression), tuned threshold | 0.9958 | 0.9732 | 0.9710 | 0.9755 | 0.9832 | 0.2505 |

The test set contains 163,867 reviews. Version 2 improves F1 from 0.9659 to 0.9733. Most of this gain comes from the threshold: with the default threshold, v2 reaches only 0.9675. The PR-AUC gain is +0.0002, which is within the noise one expects from a different sample, so we describe the improvement as modest. Version 3 selects the same model family and gives F1 0.9732, against 0.9733 for version 2. The two new features and the extra candidates therefore do not change test performance beyond noise.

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

Version 3 on the same test split has an error rate of 4.40%, with 3,916 false positives and 3,301 false negatives (`reports/error_summary_v3.json`). The pattern by review length is the same as in version 2. The confusion matrix of the selected version 3 model on the test split is: true negatives 25,446, false positives 3,916, false negatives 3,301, true positives 131,204 (`reports/figures/07_v3_confusion_matrix.png`).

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

### 4.5 Exploratory analysis

Summary statistics on the 1,092,444 cleaned reviews: review length has a median of 52 words, a mean of 63 and a maximum of 1,218. Price has a median of $39, a mean of $49 and a maximum of $1,900. Figures 1–6 in `reports/figures/` show the class distribution, the length distribution by label, price by label, the positive share by subcategory and by skin type, and the Spearman correlation matrix.

Five conclusions from the analysis:

1. **The data are strongly positive.** 82.08% of reviews are positive, so a majority-class predictor already reaches PR-AUC 0.82. Accuracy alone would be misleading.
2. **Exclamation marks are the numeric feature most related to sentiment.** Spearman correlation with the label is 0.29, against 0.06 for the upper-case ratio, 0.03 for price and −0.004 for review length. Emphatic reviews lean positive.
3. **Review length is almost unrelated to sentiment.** Its correlation with the label is essentially zero. On a log scale the lengths of positive and negative reviews differ only slightly (one-way ANOVA, F = 26.8, p ≈ 2·10⁻⁷). Length matters for error rate instead (section 4.3), not for the label.
4. **Price varies strongly by subcategory and hardly by sentiment.** One-way ANOVA of log price by subcategory gives η² = 0.22, but the correlation of price with the label is 0.03. Sunscreen, Self Tanners and Eye Care have the lowest positive shares (77.7%, 75.5%, 79.1%). Masks and Cleansers have the highest (83.5%, 83.2%).
5. **Skin type barely changes sentiment.** The positive share is between 81% and 83% for every skin type, which supports the answer to RQ2: metadata adds little.

Kruskal–Wallis tests on review length and price by subcategory agree with the ANOVA results. Correlations between the numeric features are weak to moderate (absolute values up to 0.16), so no feature is redundant.

### 4.6 Feature engineering and selection

We created two new features in version 3: exclamation count and upper-case ratio. Chi-square tests on the word n-grams show that 14,705 of 100,000 features have p < 0.01. The most strongly associated terms include "not worth", "not for", "wanted to", "broke", "to love" and "disappointed". We did not remove any n-gram. Logistic regression and linear SVM with L2 regularisation already shrink weak features, and removing them by a univariate test could remove useful negations.

Principal component analysis was applied to the four standardised numeric features only. The first four components explain 30.0%, 27.8%, 23.8% and 18.5% of the variance, so no single direction dominates. PCA was not applied to the text, which is sparse, or to the final model inputs, because the original features are interpretable and only four numeric columns are involved.

Retained: text, both categorical columns, the four numeric features. Removed: `primary_category` (constant), and the leakage fields `is_recommended`, `helpfulness` and the `total_*_feedback_count` fields.

### 4.7 What the selected model uses

Largest positive coefficients of the version 3 logistic regression: "four stars" (14.3), "not disappointed" (13.5), "love this" (11.5), "love it" (10.8) and "not greasy" (10.1). Largest negative coefficients: "not worth" (−20.5), "to love" (−18.5), "three stars" (−16.6), "not impressed" (−13.3) and "two stars" (−12.8).

Two patterns need care. First, reviewers often write their star rating in the text, so the model partly reads the stated rating rather than the sentiment. Second, negation is only partly handled: "be disappointed" and "not disappointed" are both strongly positive, while "to love" is negative, possibly because of phrases like "hard to love". Section 6 discusses this limitation.

## 5. Discussion

The results point to two conclusions. First, sentiment in these reviews is expressed in the text, and the text is well captured by a linear model over TF-IDF features. Increasing model complexity or adding metadata gives little. Second, the value of the recommender lies in ingredient overlap, not in predicting how a product will be received. A shopper who wants a product similar to a favourite will find one, but the similar product may be received very differently.

The threshold is the most practical improvement in version 2. Because the data are 82% positive, the default rule trades away recall. Tuning the threshold on validation raised F1 without touching the model.

Version 3 confirms the first conclusion. Adding two models and two features does not change test performance beyond noise, so the simpler linear model remains the best choice for this task.

## 6. Limitations

- **Single category.** The dataset covers skincare only. The conclusions do not transfer to make-up, fragrance or hair products without new data.
- **Bag-of-n-grams models.** Logistic regression and linear SVM do not model word order, negation beyond short n-grams or sarcasm. The error rise with review length is the clearest symptom.
- **Negation and stated ratings.** The model learns some negation patterns from n-grams, but phrases such as "hard to love" or "won't be disappointed" are read incorrectly. Reviews that state a star rating in the text can make the model rely on the stated number.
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

Each team member explains their own contribution at the defense. All commits to the repository were made from Sekenova Balym's account, so the Git history does not show who wrote which part. The split of work below is the actual division.

| Member | Role | Main files and sections |
|---|---|---|
| Utemuratova Zhaniya | Baseline (version 1) | `src/data.py`, `src/features.py`, `src/train.py` (v1), Sections 2, 3.1 and 4.1 (version 1) |
| Sekenova Balym (23B031433) | Versions 2 and 3, analysis, architecture, GitHub, full training and MLflow runs | `src/train.py` (v2, v3), `src/error_analysis.py`, `scripts/`, `src/recommend.py`, `src/config.py`, `tests/`, `report/ARCHITECTURE.md`, `README.md`, `report/`, `reports/`, `logs/`, `models/`, Sections 3.3-3.6, 4.2-4.4, 4.6-4.7 and 5 |
| Yermek Daryn | Streamlit demo, FastAPI service, MLflow setup and logging, deployment | `app/streamlit_app.py`, `app/api.py`, MLflow configuration and logging, Section 8 |

**Utemuratova Zhaniya** built the baseline. She chose the Sephora dataset and wrote the loading and cleaning code, including the memory-saving column selection, deduplication, label creation and the product join. She found that `primary_category` is constant and replaced it with `secondary_category`. She built the features (word TF-IDF, one-hot encoding, log price, review length) and excluded the leakage fields. She wrote the first training pipeline: the stratified split, the candidate models, the `GridSearchCV` tuning and the model selection by validation PR-AUC. This produced the version 1 result (test PR-AUC 0.9956, F1 0.9659).

**Sekenova Balym** developed versions 2 and 3 and the analysis. She added character n-grams and the validation-tuned threshold to version 2, which gave test PR-AUC 0.9958 and F1 0.9733. She added the two structural features and the ComplementNB and decision-tree candidates for version 3; on the test set version 3 does not improve on version 2 (PR-AUC 0.9958, F1 0.9732). She ran the full training of versions 1, 2 and 3 on her own computer and produced the MLflow runs. She wrote the error analysis (4.39% and 4.40% test error, broken down by review length, subcategory and skin type), the ablation script that answers RQ1-RQ3, the extra analysis, the ingredient recommender and the seven tests. She designed the project architecture, including the model version registry and one preprocessing definition shared by training and inference, fixed the version 1 prediction path, maintained the GitHub repository and wrote the README and this report.

**Yermek Daryn** built the serving and presentation layer. He created the Streamlit demo with its two tabs, the model version selector and the comparison table, and the FastAPI service (`/health`, `/versions`, `/predict`, `/similar`). He set up MLflow experiment tracking and logging, deployed the app to Streamlit Community Cloud and handled the deployment errors: the missing `available_versions` function in the cloud copy of `predict.py`, and the `KeyError: 'primary_category'` caused by mismatched versions of `features.py` and `predict.py`.

Key decisions were made jointly: the choice of task and dataset, the design of versions 2 and 3, the interpretation of the results, and the selection of the demo examples.

---

## Appendix: Reproducing the tables

| Table | Source file |
|---|---|
| Version 1 training results | `logs/train_full.log`, `models/review_model_meta.json` |
| Version 2 training results | `logs/train_v2_*.log`, `models/review_model_v2_meta.json` |
| Version 2 model card | `reports/model_card_v2.md` |
| Version 3 training results | `logs/train_v3_*.log`, `models/review_model_v3_meta.json` |
| Version 3 model card | `reports/model_card_v3.md` |
| Version 3 error analysis | `reports/error_summary_v3.json`, `reports/errors_v3_*.csv` |
| EDA, statistical tests, PCA, chi-square, v3 coefficients | `reports/extra_analysis.md`, `reports/extra_analysis.json`, `reports/figures/*.png` |
| Error analysis | `reports/error_summary_v2.json`, `reports/errors_v2_*.csv` |
| Research question ablations | `reports/rq_results.md`, `reports/rq_results.json` |
