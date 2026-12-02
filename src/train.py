"""Train, compare and save review-sentiment classifiers. Logs everything to MLflow.

Run from the project root:
    python -m src.train               # full data
    python -m src.train --sample 50000  # quick check on a subsample
"""
from __future__ import annotations

import argparse
import json

import joblib
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import LinearSVC

from src.config import (
    MLFLOW_EXPERIMENT,
    MODEL_META_PATH,
    MODEL_PATH,
    RANDOM_STATE,
)
from src.data import build_modeling_table, load_products
from src.features import build_pipeline, to_model_frame
from src.recommend import build_index, save_index


def scores(model, X):
    """Continuous positive-class score: probability if available, else the SVM margin."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    score = scores(model, X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score) if y.nunique() > 1 else float("nan"),
        "pr_auc": average_precision_score(y, score) if y.nunique() > 1 else float("nan"),
    }


def candidate_models() -> dict:
    """Baseline plus three tuned linear models on TF-IDF features."""
    return {
        "baseline_majority": (DummyClassifier(strategy="most_frequent"), None),
        "logreg": (
            LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear"),
            {"clf__C": [0.5, 1.0, 4.0]},
        ),
        "linear_svc": (
            LinearSVC(class_weight="balanced"),
            {"clf__C": [0.1, 0.5, 1.0]},
        ),
        "sgd_modified_huber": (
            SGDClassifier(loss="modified_huber", class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__alpha": [1e-5, 1e-4, 1e-3]},
        ),
    }


def main(sample: int | None = None) -> None:
    df = build_modeling_table()
    if sample:
        df = df.sample(min(sample, len(df)), random_state=RANDOM_STATE)

    X = to_model_frame(df)
    y = df["label"]

    # 70 / 15 / 15 stratified split. Test is touched exactly once, at the end.
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85, stratify=y_tv, random_state=RANDOM_STATE
    )

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    results = {}
    fitted = {}

    for name, (clf, grid) in candidate_models().items():
        with mlflow.start_run(run_name=name):
            pipe = build_pipeline(clf)
            if grid:
                # n_jobs=1: parallel folds copy the big TF-IDF matrix and run out of memory on laptops
                search = GridSearchCV(pipe, grid, cv=3, scoring="average_precision", n_jobs=1)
                search.fit(X_train, y_train)
                model = search.best_estimator_
                mlflow.log_params({k: v for k, v in search.best_params_.items()})
            else:
                model = pipe.fit(X_train, y_train)

            train_m = evaluate(model, X_train, y_train)
            val_m = evaluate(model, X_val, y_val)
            # Overfitting check: a large train-val gap in PR-AUC signals overfitting.
            mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
            mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items()})
            mlflow.log_metric("overfit_gap_pr_auc", train_m["pr_auc"] - val_m["pr_auc"])

            results[name] = {"train": train_m, "val": val_m}
            fitted[name] = model
            print(f"{name:22s} val PR-AUC={val_m['pr_auc']:.4f}  F1={val_m['f1']:.4f}  "
                  f"train-val gap={train_m['pr_auc'] - val_m['pr_auc']:.4f}")

    # Model selection uses validation PR-AUC only (threshold-free, robust to class imbalance).
    best_name = max(
        (n for n in results if n != "baseline_majority"),
        key=lambda n: results[n]["val"]["pr_auc"],
    )
    best = fitted[best_name]
    test_m = evaluate(best, X_test, y_test)
    print(f"\nВыбрана модель: {best_name}. Test PR-AUC={test_m['pr_auc']:.4f}, F1={test_m['f1']:.4f}")

    with mlflow.start_run(run_name=f"final_{best_name}"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    MODEL_META_PATH.write_text(
        json.dumps(
            {
                "selected_model": best_name,
                "n_rows": int(len(df)),
                "label_positive_share": float(y.mean()),
                "validation": results[best_name]["val"],
                "test": test_m,
                "sample": sample,
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )

    # Ingredient-similarity index for the recommender (independent of the classifier).
    save_index(build_index(load_products()))
    print(f"Сохранено: {MODEL_PATH}, индекс рекомендаций обновлён.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="обучить на подвыборке")
    args = parser.parse_args()
    main(args.sample)
