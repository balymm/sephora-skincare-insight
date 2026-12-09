"""Extra analysis for the final report.

Covers what the course brief asks for and the v2 report did not yet include:
  - exploratory data analysis: summary statistics, distributions, outliers, correlations,
    at least five plots, statistical tests (ANOVA / Kruskal-Wallis, effect sizes);
  - feature engineering: two new features, chi-square feature selection, PCA on numeric block;
  - confusion matrix and, for a linear selected model, top coefficients of the saved v3 model
    (test split, no refit). The models themselves are trained in src/train.py.

Run from the project root:
    python -m scripts.extra_analysis              # full data
    python -m scripts.extra_analysis --sample 50000
Writes reports/extra_analysis.json, reports/extra_analysis.md and reports/figures/*.png
"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.feature_selection import chi2  # noqa: E402
from sklearn.metrics import average_precision_score, confusion_matrix  # noqa: E402
from sklearn.naive_bayes import ComplementNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.config import MODEL_REGISTRY, RANDOM_STATE, REPORTS_DIR  # noqa: E402
from src.data import build_modeling_table  # noqa: E402
from src.features import CAT_COLS, NUM_COLS, TEXT_COL, build_text_block, to_model_frame  # noqa: E402
from src.train import best_threshold, evaluate, make_splits, scores  # noqa: E402

FIG_DIR = REPORTS_DIR / "figures"


def fmt(x):
    return float(round(float(x), 4))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw-text features used only in the analysis: two new ones on top of the model inputs."""
    text = (df["review_title"].fillna("").astype(str) + " " + df["review_text"].astype(str)).str.strip()
    out = pd.DataFrame(index=df.index)
    out["review_words"] = text.str.count(r"\S+")
    out["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
    out["price_log"] = np.log1p(out["price_usd"].fillna(0).clip(lower=0))
    # New feature 1: exclamation marks (emphasis, often strong opinions)
    out["exclamation_count"] = text.str.count("!")
    # New feature 2: share of upper-case letters (shouting, or a very emotional review)
    letters = text.str.count(r"[A-Za-z]")
    out["caps_ratio"] = (text.str.count(r"[A-Z]") / letters.replace(0, np.nan)).fillna(0)
    return out


def eda(df: pd.DataFrame, feats: pd.DataFrame, res: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res["n_rows"] = int(len(df))
    res["n_columns_raw_used"] = int(df.shape[1])
    res["class_share_positive"] = fmt(df["label"].mean())
    res["missing_before_cleaning_note"] = "Missing values are counted after cleaning; see missing_after_cleaning."
    res["missing_after_cleaning"] = {c: int(df[c].isna().sum()) for c in ["skin_type", "product_subcategory", "price_usd", "review_title"] if c in df}
    res["rating_counts"] = {int(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()}

    desc = feats.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]).T
    res["summary_stats"] = {c: {k: fmt(v) for k, v in row.items()} for c, row in desc.iterrows()}

    outliers = {}
    for c in ["review_words", "price_usd", "exclamation_count", "caps_ratio"]:
        q1, q3 = feats[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        share = ((feats[c] < lo) | (feats[c] > hi)).mean()
        outliers[c] = {"iqr_lower": fmt(lo), "iqr_upper": fmt(hi), "share_outside_iqr": fmt(share)}
    res["outliers_iqr"] = outliers

    corr_df = feats[["review_words", "price_log", "exclamation_count", "caps_ratio"]].assign(label=df["label"].values)
    res["spearman_correlation"] = {k: {k2: fmt(v) for k2, v in row.items()} for k, row in corr_df.corr(method="spearman").to_dict().items()}

    # Statistical tests: does review length or price differ between subcategories?
    sub = df["product_subcategory"].fillna("unknown").values
    tests = {}
    for col in ["review_words", "price_log"]:
        groups = [feats.loc[sub == g, col].values for g in np.unique(sub)]
        groups = [g for g in groups if len(g) > 1]
        f, p = stats.f_oneway(*groups)
        h, pk = stats.kruskal(*groups)
        grand = feats[col].mean()
        ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        ss_total = ((feats[col] - grand) ** 2).sum()
        tests[f"anova_{col}_by_subcategory"] = {"F": fmt(f), "p": float(p), "eta_squared": fmt(ss_between / ss_total)}
        tests[f"kruskal_{col}_by_subcategory"] = {"H": fmt(h), "p": float(pk)}
    # Does log review length differ between positive and negative reviews?
    lw = np.log1p(feats["review_words"].values)
    f, p = stats.f_oneway(lw[df["label"].values == 1], lw[df["label"].values == 0])
    tests["anova_log_review_words_by_label"] = {"F": fmt(f), "p": float(p)}
    res["statistical_tests"] = tests

    res["positive_share_by_subcategory"] = {
        str(k): {"n": int(v["n"]), "positive_share": fmt(v["positive_share"])}
        for k, v in pd.DataFrame({"label": df["label"], "sub": sub})
        .groupby("sub")["label"].agg(n="size", positive_share="mean").sort_values("n", ascending=False).head(12).iterrows()
    }
    res["positive_share_by_skin_type"] = {
        str(k): {"n": int(v["n"]), "positive_share": fmt(v["positive_share"])}
        for k, v in df.assign(skin=df["skin_type"].fillna("unknown"))
        .groupby("skin")["label"].agg(n="size", positive_share="mean").sort_values("n", ascending=False).head(8).iterrows()
    }

    # PCA on the standardised numeric block (sparse text is not reduced with PCA)
    num = feats[["review_words", "price_log", "exclamation_count", "caps_ratio"]].copy()
    num_z = StandardScaler().fit_transform(num)
    pca = PCA(random_state=RANDOM_STATE).fit(num_z)
    res["pca_numeric_explained_variance"] = [fmt(v) for v in pca.explained_variance_ratio_]
    res["pca_numeric_components"] = {"columns": list(num.columns), "pc1_loadings": [fmt(v) for v in pca.components_[0]]}

    # Plots
    fig, ax = plt.subplots(figsize=(5, 3.5))
    df["label"].map({0: "negative (<4)", 1: "positive (>=4)"}).value_counts().plot.bar(ax=ax, color=["#c0504d", "#4f81bd"])
    ax.set_title("Class distribution"); ax.set_ylabel("reviews"); ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for lab, color, name in [(0, "#c0504d", "negative"), (1, "#4f81bd", "positive")]:
        vals = np.log1p(feats.loc[df["label"] == lab, "review_words"].values)
        ax.hist(vals, bins=60, alpha=0.55, color=color, label=name, density=True)
    ax.set_xlabel("log(1 + review words)"); ax.set_ylabel("density"); ax.legend()
    ax.set_title("Review length by label")
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_review_length_by_label.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    data = [feats.loc[df["label"] == lab, "price_log"].dropna().values for lab in [0, 1]]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["negative", "positive"])
    ax.set_ylabel("log(1 + price USD)"); ax.set_title("Price by label (outliers hidden)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_price_by_label.png", dpi=150); plt.close(fig)

    top_sub = res["positive_share_by_subcategory"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = list(top_sub.keys())[::-1]
    ax.barh(names, [top_sub[n]["positive_share"] for n in names], color="#4f81bd")
    ax.axvline(df["label"].mean(), color="black", ls="--", lw=1, label="overall")
    ax.set_xlabel("positive share"); ax.set_title("Positive share by subcategory (top 12 by size)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_positive_share_by_subcategory.png", dpi=150); plt.close(fig)

    corr = corr_df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Spearman correlation")
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_spearman_correlation.png", dpi=150); plt.close(fig)

    skin = res["positive_share_by_skin_type"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(list(skin.keys()), [skin[k]["positive_share"] for k in skin], color="#9bbb59")
    ax.set_ylabel("positive share"); ax.set_title("Positive share by skin type"); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_positive_share_by_skin_type.png", dpi=150); plt.close(fig)


def models_and_diagnostics(splits, res: dict) -> None:
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits

    # Chi-square feature selection on word n-grams (train split only)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True, strip_accents="unicode")
    Ttr = vec.fit_transform(Xtr[TEXT_COL])
    chi, p = chi2(Ttr, ytr)
    names = vec.get_feature_names_out()
    res["chi2_feature_selection"] = {
        "n_word_features": int(len(names)),
        "n_p_below_0_01": int(np.sum(p < 0.01)),
        "share_p_below_0_01": fmt(np.mean(p < 0.01)),
        "top_chi2_terms": [names[i] for i in np.argsort(-chi)[:15]],
        "decision": "Kept all features for the linear models: L2-regularised logistic regression and SVM already shrink weak n-grams; the chi-square ranking is reported for transparency.",
    }

    # v3 saved model: confusion matrix and top coefficients on the test split
    model_path, meta_path = MODEL_REGISTRY["v3"]
    v3 = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    thr = meta["test"]["threshold"]
    s = scores(v3, Xte)
    pred = (s >= thr).astype(int)
    cm = confusion_matrix(yte, pred)
    res["v3_confusion_matrix_test"] = {
        "labels": ["negative", "positive"],
        "matrix": cm.tolist(),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "threshold": thr,
    }
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred neg", "pred pos"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true neg", "true pos"])
    ax.set_title("v3 confusion matrix (test)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_v3_confusion_matrix.png", dpi=150); plt.close(fig)

    clf = v3.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        # Selected model is not linear (e.g. the decision tree): report its feature importances instead
        names = v3.named_steps["features"].get_feature_names_out()
        imp = getattr(clf, "feature_importances_", None)
        if imp is not None:
            order = np.argsort(-imp)[:15]
            res["v3_top_coefficients"] = {"model": type(clf).__name__, "importances": [{"feature": str(names[i]), "importance": fmt(imp[i])} for i in order]}
        else:
            res["v3_top_coefficients"] = {"model": type(clf).__name__, "note": "no linear coefficients or importances"}
        return
    feats_names = v3.named_steps["features"].get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    res["v3_top_coefficients"] = {
        "model": type(clf).__name__,
        "negative": [{"feature": str(feats_names[i]), "coef": fmt(coef[i])} for i in order[:15]],
        "positive": [{"feature": str(feats_names[i]), "coef": fmt(coef[i])} for i in order[::-1][:15]],
    }
    top = res["v3_top_coefficients"]
    if "positive" not in top:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = [d["feature"] for d in top["positive"][:12]][::-1] + [d["feature"] for d in top["negative"][:12]]
    vals = [d["coef"] for d in top["positive"][:12]][::-1] + [d["coef"] for d in top["negative"][:12]]
    colors = ["#4f81bd"] * 12 + ["#c0504d"] * 12
    ax.barh(range(len(vals)), vals, color=colors)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("logistic regression coefficient")
    ax.set_title("v3 most informative features")
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_v3_top_coefficients.png", dpi=150); plt.close(fig)


def write_md(res: dict) -> None:
    lines = ["# Extra analysis", "", f"Rows used: {res['n_rows']:,}. Positive share: {res['class_share_positive']:.4f}.", ""]
    lines += ["## Outliers (IQR rule)", "", "| feature | lower | upper | share outside |", "|---|---|---|---|"]
    for k, v in res["outliers_iqr"].items():
        lines.append(f"| {k} | {v['iqr_lower']} | {v['iqr_upper']} | {v['share_outside_iqr']:.4f} |")
    lines += ["", "## Statistical tests", "", "| test | statistic | p-value | effect |", "|---|---|---|---|"]
    for k, v in res["statistical_tests"].items():
        stat = v.get("F", v.get("H"))
        eff = f"eta^2={v['eta_squared']}" if "eta_squared" in v else ""
        lines.append(f"| {k} | {stat} | {v['p']:.3g} | {eff} |")
    cm = res["v3_confusion_matrix_test"]
    lines += ["", "## v3 confusion matrix (test)", "", f"TN={cm['tn']:,}  FP={cm['fp']:,}  FN={cm['fn']:,}  TP={cm['tp']:,}  (threshold {cm['threshold']})"]
    lines += ["", "## PCA on numeric features", "", f"Explained variance ratio: {res['pca_numeric_explained_variance']}"]
    lines += ["", "## Chi-square feature selection (word n-grams)", "", f"{res['chi2_feature_selection']['n_p_below_0_01']:,} of {res['chi2_feature_selection']['n_word_features']:,} features have p < 0.01. {res['chi2_feature_selection']['decision']}"]
    (REPORTS_DIR / "extra_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(sample: int | None) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_modeling_table()
    if sample:
        df = df.sample(sample, random_state=RANDOM_STATE).reset_index(drop=True)
    feats = add_features(df)
    res: dict = {"sample": sample}
    eda(df, feats, res)
    splits = make_splits(df)
    models_and_diagnostics(splits, res)
    (REPORTS_DIR / "extra_analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_md(res)
    print("done:", REPORTS_DIR / "extra_analysis.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    main(ap.parse_args().sample)
