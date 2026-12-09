# Team Contributions

Skincare Insight: sentiment prediction for Sephora reviews and ingredient-based product recommendation.
Each team member explains their own contribution at the defense.

| Member | Role | Files / sections |
|---|---|---|
| Utemuratova Zhaniya | Baseline (v1): data, features, first model | `src/data.py`, `src/features.py`, `src/train.py` (v1), report Sections 2, 3.1 and 4.1 (version 1) |
| Sekenova Balym (23B031433) | Improved versions (v2, v3), analysis, architecture, GitHub, all training runs | `src/train.py` (v2, v3), `src/error_analysis.py`, `src/recommend.py`, `src/config.py`, `scripts/`, `tests/`, `ARCHITECTURE.md`, `README.md`, `report/`, `reports/`, `logs/`, `models/` |
| Yermek Daryn | Serving, experiment tracking and demo | `app/streamlit_app.py`, `app/api.py` (FastAPI), MLflow tracking and run logging, report section on the demo |

## Zhaniya: baseline (v1)

- Chose the Sephora dataset (Kaggle) and wrote the loading and cleaning code (`src/data.py`).
  Only the needed columns are loaded (`usecols`) so the data fits in memory.
  Removed duplicates by product, author, time and text, as well as empty and invalid ratings.
  Label: `label = rating >= 4`.
- Found that `primary_category` is constant and used `secondary_category` as `product_subcategory` instead.
  Fixed the join with the product table: the price is taken from it when reviews have no `price_usd`.
- Built the features (`src/features.py`): TF-IDF on title and body, one-hot encoding for skin type and subcategory, log price, review length.
  Excluded fields that only exist after a review is read (`is_recommended`, `helpfulness`, `total_*_feedback_count`) to prevent leakage.
- Wrote the baseline pipeline: stratified 70/15/15 split, candidates (majority-class baseline, logistic regression, LinearSVC, SGD), C tuned with `GridSearchCV`, selection by validation PR-AUC.
  v1 result: logistic regression, test PR-AUC 0.9956, F1 0.9659.

## Balym: improved versions, analysis, architecture and repository

**Versions v2 and v3**
- Developed v2: character n-grams, a threshold tuned on the validation set (0.2613) and a model card.
  Test PR-AUC 0.9958, F1 0.9733 (0.9675 with the default threshold).
- Developed v3: two extra structural features (`exclamation_count`, `caps_ratio`) and two extra candidates (ComplementNB, DecisionTree), with a validation-tuned threshold (0.2505).
  Test PR-AUC 0.9958, F1 0.9732, so v3 does not improve on v2.
  Concluded that most of the v1 to v2 gain comes from the threshold, not from the features.
- Ran the full training of v1, v2 and v3 on her own computer; the logs (`train_full.log`, `train_v2_20261204_211851.log`, `train_v3_20261208_083927.log`) and the model files come from these runs.

**Analysis**
- Error analysis for v2 and v3 (`src/error_analysis.py`): 4.39% and 4.40% test error, broken down by review length, subcategory and skin type, with CSV exports of the misclassified reviews.
- Ablation script (`scripts/ablation_rq.py`) and answers to RQ1-RQ3.
- Extra analysis (`scripts/extra_analysis.py`): EDA, statistical tests, PCA, chi-square and v3 coefficients, with the figures in `reports/figures/`.
- Comparison of the versions on the same test set (3,624 reviews where v1 is wrong and v3 is right, 1,843 in the opposite direction).
- Ingredient recommender (TF-IDF and cosine similarity), the `ast.literal_eval` parsing fix and 7 tests (`python -m pytest -q`).

**Architecture, repository and documents**
- Project architecture: folder structure, model version registry, one preprocessing definition shared by training and inference (`ARCHITECTURE.md`).
- The fix for the v1 prediction (the constant `primary_category` column).
- GitHub repository: all commits, merging the team's work, history clean-up and fixing the version mismatch between `features.py` and `predict.py` that broke the cloud app.
- README, the report and checking the requirements against the course PDF.

## Daryn: serving, experiment tracking and demo

- Built the Streamlit demo (`app/streamlit_app.py`): two tabs (review sentiment and ingredient search), a model version selector and a table comparing the versions in the sidebar.
  Wrote the interface in English and replaced "unknown" labels with "no data".
- Set up the hosted app on Streamlit Community Cloud.
- FastAPI service (`app/api.py`): `/health`, `/versions`, `/predict`, `/similar`.
- MLflow experiment tracking (`sephora-review-sentiment`) and logging of the training runs.
- Prepared the demo examples: reviews with real skin type, subcategory and price values, including cases where the versions disagree.

## Shared

Key decisions were made together: choice of task and dataset, the design of v2 and v3, interpretation of results.
All commits to the repository were made from Balym's account, so the Git history does not show individual authorship; the split above is the actual division of work.

## Use of AI tools

An AI assistant (Claude) was used during development for code suggestions, debugging and drafting documentation. The team reviewed and tested the code and text, and each member is responsible for the parts listed above.

## Confirmation

| Member | Confirmed |
|---|---|
| Utemuratova Zhaniya | |
| Sekenova Balym | |
| Yermek Daryn | |