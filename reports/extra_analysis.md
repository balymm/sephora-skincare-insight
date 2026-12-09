# Extra analysis

Rows used: 1,092,444. Positive share: 0.8208.

## Outliers (IQR rule)

| feature | lower | upper | share outside |
|---|---|---|---|
| review_words | -33.5 | 146.5 | 0.0489 |
| price_usd | -30.5 | 117.5 | 0.0419 |
| exclamation_count | -3.0 | 5.0 | 0.0329 |
| caps_ratio | -0.0024 | 0.0681 | 0.0675 |

## Statistical tests

| test | statistic | p-value | effect |
|---|---|---|---|
| anova_review_words_by_subcategory | 580.7351 | 0 | eta^2=0.0063 |
| kruskal_review_words_by_subcategory | 8244.4222 | 0 |  |
| anova_price_log_by_subcategory | 26239.0473 | 0 | eta^2=0.2237 |
| kruskal_price_log_by_subcategory | 286594.6781 | 0 |  |
| anova_log_review_words_by_label | 26.7979 | 2.26e-07 |  |

## v3 confusion matrix (test)

TN=25,446  FP=3,916  FN=3,301  TP=131,204  (threshold 0.2505329295654666)

## PCA on numeric features

Explained variance ratio: [0.2996, 0.2776, 0.2377, 0.1852]

## Chi-square feature selection (word n-grams)

14,705 of 100,000 features have p < 0.01. Kept all features for the linear models: L2-regularised logistic regression and SVM already shrink weak n-grams; the chi-square ranking is reported for transparency.
