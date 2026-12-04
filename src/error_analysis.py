"""Error analysis of the saved model on the test set (post-training, no retraining).

Writes to reports/:
  errors_<version>_false_positives.csv  - negative reviews predicted positive (most confident first)
  errors_<version>_false_negatives.csv  - positive reviews predicted negative (most confident first)
  error_summary_<version>.json          - counts and error rates by review length, skin type, category

Run from the project root:
    python -m src.error_analysis
"""
from __future__ import annotations

import json

import mlflow
import pandas as pd

from src.config import MLFLOW_EXPERIMENT, MODEL_META_PATH, MODEL_VERSION, RANDOM_STATE, REPORTS_DIR
from src.data import build_modeling_table
from src.predict import load_meta, load_model
from src.train import make_splits, scores

KEEP_COLS = ["review_title", "review_text", "rating", "skin_type", "product_subcategory", "price_usd"]
LENGTH_BINS = [0, 5, 20, 50, 10_000]
LENGTH_LABELS = ["1-5 слов", "6-20 слов", "21-50 слов", "51+ слов"]


def main(top_n: int = 200) -> None:
    if not MODEL_META_PATH.exists():
        raise FileNotFoundError(f"Сначала обучите {MODEL_VERSION}: `python -m src.train`. Нет {MODEL_META_PATH}.")
    meta = load_meta(MODEL_VERSION)
    model = load_model(MODEL_VERSION)
    threshold = float(meta["decision_threshold"])

    df = build_modeling_table()
    if meta.get("sample"):
        # reproduce the exact subsample used for training, so the test split matches
        df = df.sample(min(meta["sample"], len(df)), random_state=RANDOM_STATE)
    _, _, (X_test, y_test) = make_splits(df)
    test_rows = df.loc[X_test.index].copy()

    score = scores(model, X_test)
    pred = (score >= threshold).astype(int)
    test_rows["score"] = score
    test_rows["predicted"] = pred
    test_rows["label"] = y_test.values
    test_rows["review_words"] = X_test["review_words"].values
    test_rows["correct"] = test_rows["predicted"] == test_rows["label"]

    fp = test_rows[(test_rows.label == 0) & (test_rows.predicted == 1)].sort_values("score", ascending=False)
    fn = test_rows[(test_rows.label == 1) & (test_rows.predicted == 0)].sort_values("score")

    def error_rate(group: pd.DataFrame) -> dict:
        return {"n": int(len(group)), "error_rate": round(float(1 - group["correct"].mean()), 4)}

    by_length = {
        str(lbl): error_rate(sub)
        for lbl, sub in test_rows.groupby(pd.cut(test_rows.review_words, LENGTH_BINS, labels=LENGTH_LABELS), observed=True)
    }
    by_skin = {str(k): error_rate(v) for k, v in test_rows.groupby(test_rows.skin_type.fillna("unknown"))}
    subcat = test_rows.product_subcategory.fillna("unknown")
    by_category = {str(k): error_rate(test_rows[subcat == k]) for k in subcat.value_counts().head(10).index}

    summary = {
        "version": MODEL_VERSION,
        "decision_threshold": threshold,
        "test_rows": int(len(test_rows)),
        "test_error_rate": round(float(1 - test_rows["correct"].mean()), 4),
        "false_positives": int(len(fp)),
        "false_negatives": int(len(fn)),
        "by_review_length": by_length,
        "by_skin_type": by_skin,
        "by_product_subcategory_top10": by_category,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fp_path = REPORTS_DIR / f"errors_{MODEL_VERSION}_false_positives.csv"
    fn_path = REPORTS_DIR / f"errors_{MODEL_VERSION}_false_negatives.csv"
    summary_path = REPORTS_DIR / f"error_summary_{MODEL_VERSION}.json"
    fp.head(top_n)[KEEP_COLS + ["score"]].to_csv(fp_path, index=False)
    fn.head(top_n)[KEEP_COLS + ["score"]].to_csv(fn_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=f"{MODEL_VERSION}_error_analysis"):
        mlflow.set_tags({"model_version": MODEL_VERSION, "stage": "error_analysis"})
        mlflow.log_metrics({"test_error_rate": summary["test_error_rate"],
                            "false_positives": summary["false_positives"],
                            "false_negatives": summary["false_negatives"]})
        for path in (fp_path, fn_path, summary_path):
            mlflow.log_artifact(str(path), artifact_path="error_analysis")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nОтчёты: {fp_path}, {fn_path}, {summary_path}")


if __name__ == "__main__":
    main()
