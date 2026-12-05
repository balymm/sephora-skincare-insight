# Research question results

Data rows: 1,092,444. Split: 70/15/15 stratified, random_state=42. Logistic regression, C=4.0. Threshold tuned on validation (max F1), reported on test.

| Model | Features | Test PR-AUC | Test F1 |
|---|---|---|---|
| Text only | review text (word TF-IDF) | 0.9956 | 0.9725 |
| Metadata only | skin type, subcategory, price, length | 0.8344 | 0.9016 |
| Text + metadata | all features (word TF-IDF) | 0.9956 | 0.9723 |

## RQ1 and RQ2

- RQ1: text alone reaches PR-AUC 0.9956 against 0.9956 with metadata added.
- RQ2: metadata alone reaches PR-AUC 0.8344. Adding it to the text changes PR-AUC by +0.0000 and F1 by -0.0001.

## RQ3

Products used: 1748 (at least 30 reviews each), k=5.

| Comparison | Mean absolute gap in positive share |
|---|---|
| Ingredient neighbours | 0.1036 |
| Random pairs | 0.1202 |

Spearman correlation between ingredient similarity and sentiment gap over 1,259,457 pairs: rho = -0.0083, p = 1.77e-20.
