# Team Contributions

Skincare Insight: sentiment prediction for Sephora reviews and ingredient-based product recommendation.
Each team member explains their own contribution at the defense.

| Member | Role | What was done | Files / sections |
|---|---|---|---|
| Utemuratova Zhaniya | Baseline (v1) | Data cleaning, features, first model | `src/data.py`, `src/features.py`, `src/train.py` (v1), "Data" and "Baseline" sections |
| Sekenova Balym (23B031433) | Model v2, analysis, architecture and GitHub | Second training run, threshold, error analysis, research questions, architecture, repository | `src/train.py` (v2), `src/error_analysis.py`, `scripts/ablation_rq.py`, `src/config.py`, `ARCHITECTURE.md`, `reports/`, `tests/` |
| Yermek Daryn | Demo, deployment, full training runs | Streamlit app, cloud deployment, full training on his own machine | `app/streamlit_app.py`, `app/api.py`, `src/predict.py`, `logs/`, `models/` |

## Zhaniya: data and baseline (v1)

- Chose the Sephora dataset (Kaggle) and wrote the loading and cleaning code (`src/data.py`).
  Only the needed columns are loaded (`usecols`) so the data fits in memory.
  Removed duplicates by product, author, time and text, as well as empty and invalid ratings.
  Label: `label = rating >= 4`.
- Found that `primary_category` is constant and used `secondary_category` as `product_subcategory` instead.
  Fixed the join with the product table: the price is taken from it when reviews have no `price_usd`.
- Built the features (`src/features.py`): TF-IDF on title and body, one-hot encoding for skin type and subcategory, log price, review length.
  Excluded fields that only exist after a review is read (`is_recommended`, `helpfulness`, `total_*_feedback_count`) to prevent leakage.
- Wrote the baseline: stratified 70/15/15 split, candidates (baseline, logistic regression, LinearSVC, SGD), C tuned with `GridSearchCV`, selection by validation PR-AUC.
  v1 result: logistic regression, test PR-AUC 0.9956, F1 0.9659.

## Balym: model v2, analysis and architecture

- Developed v2: character n-grams, a threshold tuned on the validation set (0.2613), a model card, and logging of every run to both file and console.
  Result: test PR-AUC 0.9958, F1 0.9733 (0.9675 with the default threshold).
- Implemented error analysis (`src/error_analysis.py`): 4.39% test error, broken down by review length, subcategory and skin type.
  Documented the known limitation: a short, rude review can still receive a high positive probability.
- Wrote the ablation script (`scripts/ablation_rq.py`) and answered the research questions.
  Text carries almost all of the signal, metadata adds nothing, and similar ingredients are weak predictors of sentiment.
- Built the ingredient recommender (TF-IDF and cosine similarity), fixed the parsing with `ast.literal_eval` and added a test.
  Wrote 7 tests, run with `python -m pytest -q`.
- Designed the project architecture: folder structure, model version registry, and a single preprocessing definition shared by training and inference (`ARCHITECTURE.md`).
- Maintained the GitHub repository: all commits, merging the team's work, history fixes and version conflicts.
  Wrote the README and the draft report.

## Daryn: Streamlit, deployment and full runs

- Built the Streamlit demo with two tabs (review sentiment and ingredient search), a model version selector and a v1 vs v2 metrics comparison in the sidebar.
  Wrote the interface in English.
- Deployed the app to Streamlit Cloud and resolved two deployment errors: the missing `available_versions` function in the cloud copy of `predict.py`, and `KeyError: 'primary_category'` caused by mismatched versions of `features.py` and `predict.py`.
- Ran the full training on his own machine (v1 and v2 on all data).
  The logs (`logs/`) and saved models (`models/`) come from his runs.
- Set up the FastAPI service (`/health`, `/versions`, `/predict`, `/similar`) with model version selection.

## Overall

Key decisions were made together: choice of task and dataset, v2 architecture, interpretation of results.
All commits to the repository were made from Balym's account; the actual authorship of the work is shown in the table above.