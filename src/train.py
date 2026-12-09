"""Train, compare and save review-sentiment classifiers (model version v3). Logs to MLflow.

Version v2 changes compared with v1:
  1. Word + character n-gram TF-IDF features (robust to typos and slang).
  2. Decision threshold chosen on the validation set (maximises F1), not the default 0.5 / 0.0.
  3. Every run is tagged with the model version and logged next to v1 metrics for comparison.

Run from the project root:
    python -m src.train                  # full data, v3
    python -m src.train --sample 50000   # quick check on a subsample
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    LOGS_DIR,
    MLFLOW_EXPERIMENT,
    MODEL_META_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_STATE,
    REPORTS_DIR,
    ROOT,
    V1_META_PATH,
    V2_META_PATH,
)
from src.data import build_modeling_table, load_products
from src.features import (
    NUM_COLS_V3,
    build_pipeline,
    build_structured_tree_pipeline,
    build_word_nb_pipeline,
    to_model_frame,
)
from src.recommend import build_index, save_index


def scores(model, X) -> np.ndarray:
    """Continuous positive-class score: probability if available, else the SVM margin."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(model) -> float:
    """Threshold that sklearn's own predict() uses: 0.5 for probabilities, 0 for margins."""
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def best_threshold(y_true, score) -> tuple[float, float]:
    """Threshold on the validation set that maximises F1. Returns (threshold, F1)."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))  # the last PR point has no threshold
    return float(thresholds[best]), float(f1[best])


def evaluate(score, y, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score) if y.nunique() > 1 else float("nan"),
        "pr_auc": average_precision_score(y, score) if y.nunique() > 1 else float("nan"),
    }


def make_splits(df, extra: bool = MODEL_VERSION >= "v3"):
    """Stratified 70 / 15 / 15 split. Shared with error_analysis so both see the same test set.

    extra=True adds the v3 features; v1 and v2 need their own frame layout.
    """
    X = to_model_frame(df, extra=extra)
    y = df["label"]
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85, stratify=y_tv, random_state=RANDOM_STATE
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def _linear_pipeline(clf, use_char: bool):
    return build_pipeline(clf, use_char=use_char, num_cols=NUM_COLS_V3)


def _nb_pipeline(clf, use_char: bool):
    return build_word_nb_pipeline(clf)  # word TF-IDF only; use_char is not used by this model


def _tree_pipeline(clf, use_char: bool):
    return build_structured_tree_pipeline(clf)


def candidate_models() -> dict:
    """v3 candidates: baseline, two linear models, a multinomial-style text model and a tree.

    Each entry is (pipeline builder, classifier, grid). Four models besides the baseline,
    so the comparison meets the course requirement. Class imbalance: class_weight="balanced"
    for the linear models and the tree; ComplementNB is trained on the imbalanced data.
    """
    return {
        "baseline_majority": (_linear_pipeline, DummyClassifier(strategy="most_frequent"), None),
        "logreg": (
            _linear_pipeline,
            LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear"),
            {"clf__C": [0.5, 1.0, 4.0]},
        ),
        "linear_svc": (
            _linear_pipeline,
            LinearSVC(class_weight="balanced", max_iter=5000),
            {"clf__C": [0.1, 0.5, 1.0]},
        ),
        "complement_nb": (
            _nb_pipeline,
            ComplementNB(),
            {"clf__alpha": [0.1, 0.5, 1.0]},
        ),
        "decision_tree": (
            _tree_pipeline,
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__max_depth": [6, 10]},
        ),
    }


def v1_reference() -> dict:
    """Test metrics of v1 for the comparison in MLflow and in the meta file (if v1 exists)."""
    if not V1_META_PATH.exists():
        return {}
    v1 = json.loads(V1_META_PATH.read_text(encoding="utf-8"))
    return {"v1_selected_model": v1.get("selected_model"), **{f"v1_test_{k}": v for k, v in v1["test"].items()}}


def v2_reference() -> dict:
    """Test metrics of v2 for the comparison in the model card (if v2 exists)."""
    if not V2_META_PATH.exists():
        return {}
    v2 = json.loads(V2_META_PATH.read_text(encoding="utf-8"))
    return {
        "v2_selected_model": v2.get("selected_model"),
        "v2_test_pr_auc": v2["test"]["pr_auc"],
        "v2_test_f1": v2["test"]["f1"],
    }


def code_version() -> str:
    """Git commit of the code that produced a model ('+dirty' if uncommitted changes exist)."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_model_card(meta: dict) -> Path:
    """Human-readable summary generated from the same numbers as the meta file."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"model_card_{meta['version']}.md"
    rows = "\n".join(
        f"| {name} | {m['pr_auc']:.4f} | {m['f1']:.4f} | {m['threshold']:.3f} |"
        for name, m in meta["candidates_val"].items()
    )
    t, t_def = meta["test"], meta["test_with_default_threshold"]
    lines = [
        f"# Model card: {meta['version']}",
        "",
        f"- Создана (UTC): {meta['created_utc']}",
        f"- Код (git): {meta['code_commit']}",
        f"- Признаки: {meta['features']}",
        f"- Выбранная модель: {meta['selected_model']}",
        f"- Порог решения: {meta['decision_threshold']:.4f} ({meta['threshold_rule']})",
        f"- Строк в данных: {meta['n_rows']}, подвыборка: {meta['sample'] or 'нет (полные данные)'}",
        f"- Лог обучения: {meta['log_file'] or 'не сохранён'}",
        "",
        "## Кандидаты (validation, порог подобран по валидации)",
        "",
        "| Модель | Val PR-AUC | Val F1 | Порог |",
        "|---|---|---|---|",
        rows,
        "",
        "## Тест (выбранная модель)",
        "",
        f"- С порогом по валидации: PR-AUC {t['pr_auc']:.4f}, F1 {t['f1']:.4f}, precision {t['precision']:.4f}, recall {t['recall']:.4f}",
        f"- С порогом по умолчанию: PR-AUC {t_def['pr_auc']:.4f}, F1 {t_def['f1']:.4f}",
        "",
        "## Сравнение с v1",
        "",
    ]
    ref = meta.get("v1_reference") or {}
    if ref.get("v1_test_pr_auc") is not None:
        lines.append(f"- v1 ({ref.get('v1_selected_model')}): test PR-AUC {ref['v1_test_pr_auc']:.4f}, F1 {ref['v1_test_f1']:.4f}")
    if ref.get("v2_test_pr_auc") is not None:
        lines.append(f"- v2 ({ref.get('v2_selected_model')}): test PR-AUC {ref['v2_test_pr_auc']:.4f}, F1 {ref['v2_test_f1']:.4f}")
    lines.append(f"- {meta['version']} ({meta['selected_model']}): test PR-AUC {t['pr_auc']:.4f}, F1 {t['f1']:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(sample: int | None = None, use_char: bool = True, log_file: str | None = None) -> None:
    df = build_modeling_table()
    if sample:
        df = df.sample(min(sample, len(df)), random_state=RANDOM_STATE)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = make_splits(df)
    reference = {**v1_reference(), **v2_reference()}

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    results, fitted = {}, {}

    for name, (builder, clf, grid) in candidate_models().items():
        run_name = f"{MODEL_VERSION}_{name}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({"model_version": MODEL_VERSION, "features": "word+char" if use_char else "word"})
            pipe = builder(clf, use_char)
            if grid:
                # n_jobs=1: parallel folds copy the big TF-IDF matrix and run out of memory on laptops
                search = GridSearchCV(pipe, grid, cv=3, scoring="average_precision", n_jobs=1)
                search.fit(X_train, y_train)
                model = search.best_estimator_
                mlflow.log_params(search.best_params_)
            else:
                model = pipe.fit(X_train, y_train)

            train_s, val_s = scores(model, X_train), scores(model, X_val)
            thr_default = default_threshold(model)
            val_default = evaluate(val_s, y_val, thr_default)
            if name == "baseline_majority":
                thr_tuned = thr_default  # a constant predictor has nothing to tune
            else:
                thr_tuned, _ = best_threshold(y_val, val_s)
            val_m = evaluate(val_s, y_val, thr_tuned)
            train_m = evaluate(train_s, y_train, thr_tuned)

            mlflow.log_param("decision_threshold", thr_tuned)
            mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items() if k != "threshold"})
            mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items() if k != "threshold"})
            mlflow.log_metric("val_f1_default_threshold", val_default["f1"])
            mlflow.log_metric("overfit_gap_pr_auc", train_m["pr_auc"] - val_m["pr_auc"])

            results[name] = {"train": train_m, "val": val_m, "val_default_threshold": val_default}
            fitted[name] = (model, thr_tuned)
            print(
                f"{name:18s} val PR-AUC={val_m['pr_auc']:.4f}  F1={val_m['f1']:.4f} "
                f"(default thr F1={val_default['f1']:.4f})  thr={thr_tuned:.3f}  "
                f"gap={train_m['pr_auc'] - val_m['pr_auc']:.4f}"
            )

    # Selection uses validation PR-AUC only (threshold-free, robust to class imbalance).
    best_name = max(
        (n for n in results if n != "baseline_majority"),
        key=lambda n: results[n]["val"]["pr_auc"],
    )
    best, thr = fitted[best_name]
    test_s = scores(best, X_test)
    test_m = evaluate(test_s, y_test, thr)
    test_default = evaluate(test_s, y_test, default_threshold(best))
    print(
        f"\nВыбрана модель: {best_name} ({MODEL_VERSION}). Порог={thr:.3f}. "
        f"Test PR-AUC={test_m['pr_auc']:.4f}, F1={test_m['f1']:.4f} "
        f"(с порогом по умолчанию F1={test_default['f1']:.4f})"
    )

    with mlflow.start_run(run_name=f"{MODEL_VERSION}_final_{best_name}"):
        mlflow.set_tags({"model_version": MODEL_VERSION, "selected": "true"})
        mlflow.log_param("selected_model", best_name)
        mlflow.log_param("decision_threshold", thr)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items() if k != "threshold"})
        mlflow.log_metric("test_f1_default_threshold", test_default["f1"])
        mlflow.log_metrics({k: v for k, v in reference.items() if isinstance(v, float)})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    meta = {
        "version": MODEL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": best_name,
        "features": f"{'word+char' if use_char else 'word'} TF-IDF + one-hot categories + numeric {NUM_COLS_V3}",
        "decision_threshold": thr,
        "threshold_rule": "maximise F1 on validation set",
        "n_rows": int(len(df)),
        "label_positive_share": float(df["label"].mean()),
        "validation": results[best_name]["val"],
        "test": test_m,
        "test_with_default_threshold": test_default,
        "candidates_val": {n: r["val"] for n, r in results.items()},
        "v1_reference": reference,
        "sample": sample,
        "code_commit": code_version(),
        "log_file": str(Path(log_file).relative_to(ROOT)) if log_file else None,
    }
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    card = write_model_card(meta)

    # Ingredient-similarity index for the recommender (independent of the classifier).
    save_index(build_index(load_products()))
    print(f"Сохранено: {MODEL_PATH} и {MODEL_META_PATH}; карточка: {card}; индекс рекомендаций обновлён.")


class _Tee:
    """Write everything to the console and to a log file at the same time."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="обучить на подвыборке")
    parser.add_argument("--no-char", action="store_true", help="только word-признаки (как v1)")
    args = parser.parse_args()

    # Every run writes its own timestamped log, so the console output is never lost.
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"train_{MODEL_VERSION}_{datetime.now():%Y%m%d_%H%M%S}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = _Tee(old_out, log)
        try:
            print(f"Лог обучения: {log_path}")
            main(args.sample, use_char=not args.no_char, log_file=str(log_path))
        finally:
            sys.stdout, sys.stderr = old_out, old_err

