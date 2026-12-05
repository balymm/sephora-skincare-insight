"""Answers the three research questions of the project.

RQ1  How much sentiment signal is carried by the review text alone?
RQ2  Do skin type, product subcategory and price add signal beyond the text?
RQ3  Do products with similar ingredient lists receive similar sentiment?

Run from the project root (after the raw CSVs are in data/raw/):
    python -u -m scripts.ablation_rq             # full data, about 30-40 minutes on a laptop
    python -u -m scripts.ablation_rq --sample 50000   # quick check

Writes reports/rq_results.json and reports/rq_results.md. Uses the same
split (make_splits) as src.train, so test numbers are comparable with v1 and v2.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from src.config import RANDOM_STATE, REPORTS_DIR  # noqa: E402
from src.data import build_modeling_table  # noqa: E402
from src.features import CAT_COLS, NUM_COLS, TEXT_COL, build_pipeline  # noqa: E402
from src.recommend import load_index  # noqa: E402
from src.train import best_threshold, evaluate, make_splits, scores  # noqa: E402

C_VALUE = 4.0  # the C that v1 selected for logistic regression; fixed here to keep the ablation fast


def make_classifier() -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", C=C_VALUE)


def text_only_pipeline() -> Pipeline:
    text = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True, strip_accents="unicode"
    )
    pre = ColumnTransformer([("text", text, TEXT_COL)])
    return Pipeline([("features", pre), ("clf", make_classifier())])


def meta_only_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    return Pipeline([("features", pre), ("clf", make_classifier())])


def full_word_pipeline() -> Pipeline:
    # text + metadata, word features only: the like-for-like comparison with the two ablations
    return build_pipeline(make_classifier(), use_char=False)


def fit_and_score(name: str, pipe: Pipeline, splits) -> dict:
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
    t0 = time.time()
    pipe.fit(X_train, y_train)
    thr, val_f1 = best_threshold(y_val, scores(pipe, X_val))
    test = evaluate(scores(pipe, X_test), y_test, thr)
    print(f"[{name}] test PR-AUC={test['pr_auc']:.4f}  F1={test['f1']:.4f}  thr={thr:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return {"test_pr_auc": test["pr_auc"], "test_f1": test["f1"], "threshold": thr, "val_f1": val_f1}


def rq3_similarity(df: pd.DataFrame, min_reviews: int = 30, k: int = 5) -> dict:
    """Do ingredient neighbours share sentiment? Compares k nearest neighbours with random pairs."""
    stats = df.groupby("product_id")["label"].agg(["mean", "size"])
    stats = stats[stats["size"] >= min_reviews]

    index = load_index()
    ids = index.products["product_id"].to_numpy()
    keep = np.where(np.isin(ids, stats.index))[0]
    if len(keep) < k + 2:
        raise RuntimeError("Too few products with reviews and ingredient lists for RQ3.")

    pos_share = stats.loc[ids[keep], "mean"].to_numpy(dtype=float)
    M = index.matrix[keep]
    S = (M @ M.T).toarray().astype(np.float32)
    np.fill_diagonal(S, -1.0)

    nn = np.argsort(-S, axis=1)[:, :k]
    neighbour_gap = np.abs(pos_share[:, None] - pos_share[nn]).mean()

    rng = np.random.default_rng(RANDOM_STATE)
    rand = rng.integers(0, len(keep), size=(len(keep), k))
    random_gap = np.abs(pos_share[:, None] - pos_share[rand]).mean()

    iu = np.triu_indices(len(keep), k=1)
    sim_pairs = S[iu]
    gap_pairs = np.abs(pos_share[iu[0]] - pos_share[iu[1]])
    mask = sim_pairs > 0
    rho, p_value = spearmanr(sim_pairs[mask], gap_pairs[mask])

    return {
        "products_used": int(len(keep)),
        "min_reviews_per_product": min_reviews,
        "k_neighbours": k,
        "mean_abs_gap_neighbours": float(neighbour_gap),
        "mean_abs_gap_random": float(random_gap),
        "spearman_similarity_vs_gap": float(rho),
        "spearman_p_value": float(p_value),
        "pairs_with_similarity_above_zero": int(mask.sum()),
    }


def write_markdown(results: dict, path: Path) -> None:
    a, r3 = results["models"], results["rq3"]
    lines = [
        "# Research question results",
        "",
        f"Data rows: {results['n_rows']:,}. Split: 70/15/15 stratified, random_state={RANDOM_STATE}. "
        f"Logistic regression, C={C_VALUE}. Threshold tuned on validation (max F1), reported on test.",
        "",
        "| Model | Features | Test PR-AUC | Test F1 |",
        "|---|---|---|---|",
        f"| Text only | review text (word TF-IDF) | {a['text_only']['test_pr_auc']:.4f} | {a['text_only']['test_f1']:.4f} |",
        f"| Metadata only | skin type, subcategory, price, length | {a['meta_only']['test_pr_auc']:.4f} | {a['meta_only']['test_f1']:.4f} |",
        f"| Text + metadata | all features (word TF-IDF) | {a['full_word']['test_pr_auc']:.4f} | {a['full_word']['test_f1']:.4f} |",
        "",
        "## RQ1 and RQ2",
        "",
        f"- RQ1: text alone reaches PR-AUC {a['text_only']['test_pr_auc']:.4f} against {a['full_word']['test_pr_auc']:.4f} with metadata added.",
        f"- RQ2: metadata alone reaches PR-AUC {a['meta_only']['test_pr_auc']:.4f}. Adding it to the text changes PR-AUC by "
        f"{a['full_word']['test_pr_auc'] - a['text_only']['test_pr_auc']:+.4f} and F1 by {a['full_word']['test_f1'] - a['text_only']['test_f1']:+.4f}.",
        "",
        "## RQ3",
        "",
        f"Products used: {r3['products_used']} (at least {r3['min_reviews_per_product']} reviews each), k={r3['k_neighbours']}.",
        "",
        "| Comparison | Mean absolute gap in positive share |",
        "|---|---|",
        f"| Ingredient neighbours | {r3['mean_abs_gap_neighbours']:.4f} |",
        f"| Random pairs | {r3['mean_abs_gap_random']:.4f} |",
        "",
        f"Spearman correlation between ingredient similarity and sentiment gap over "
        f"{r3['pairs_with_similarity_above_zero']:,} pairs: rho = {r3['spearman_similarity_vs_gap']:.4f}, "
        f"p = {r3['spearman_p_value']:.3g}.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="use a random subsample (quick check)")
    args = parser.parse_args()

    df = build_modeling_table()
    if args.sample:
        df = df.sample(min(args.sample, len(df)), random_state=RANDOM_STATE)
    print(f"Rows: {len(df):,}, positive share {df['label'].mean():.4f}", flush=True)

    splits = make_splits(df)
    models = {
        "text_only": fit_and_score("text only", text_only_pipeline(), splits),
        "meta_only": fit_and_score("metadata only", meta_only_pipeline(), splits),
        "full_word": fit_and_score("text + metadata", full_word_pipeline(), splits),
    }

    print("[RQ3] ingredient neighbours vs sentiment ...", flush=True)
    rq3 = rq3_similarity(df)
    print(f"[RQ3] neighbour gap {rq3['mean_abs_gap_neighbours']:.4f} vs random {rq3['mean_abs_gap_random']:.4f}", flush=True)

    results = {"n_rows": int(len(df)), "sample": args.sample, "models": models, "rq3": rq3}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "rq_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(results, REPORTS_DIR / "rq_results.md")
    print(f"Saved: {REPORTS_DIR / 'rq_results.md'} and rq_results.json", flush=True)


if __name__ == "__main__":
    main()
