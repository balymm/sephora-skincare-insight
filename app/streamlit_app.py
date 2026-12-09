"""Streamlit demo: Sephora review sentiment and ingredient-based product similarity.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.predict import available_versions, default_version, model_info, predict_review  # noqa: E402
from src.recommend import load_index  # noqa: E402

NO_DATA = "no data"

SKIN_TYPES = {
    "unknown": "not specified",
    "dry": "dry",
    "oily": "oily",
    "combination": "combination",
    "normal": "normal",
}
SUBCATEGORIES = [
    "Moisturizers",
    "Cleansers",
    "Treatments",
    "Eye Care",
    "Masks",
    "Mini Size",
    "Lip Balms & Treatments",
    "Sunscreen",
    "Value & Gift Sets",
    "Self Tanners",
    "unknown",
]
VERSION_NAMES = {"v1": "v1 · baseline", "v2": "v2 · improved", "v3": "v3 · extended candidates"}

SAMPLE_REVIEW = "This moisturizer is lightweight and my dry skin feels hydrated all day."
SAMPLE_INGREDIENTS = "Water, Glycerin, Niacinamide, Dimethicone, Butylene Glycol, Panthenol"

CSS = """
<style>
.hero {
    padding: 1.6rem 2rem;
    border-radius: 18px;
    background: linear-gradient(135deg, #3b0764 0%, #be185d 60%, #f472b6 100%);
    color: white;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 30px rgba(190, 24, 93, 0.25);
}
.hero h1 { margin: 0; font-size: 2.2rem; color: white; }
.hero p { margin: 0.4rem 0 0 0; opacity: 0.92; font-size: 1.02rem; }
.card {
    padding: 1.2rem 1.4rem;
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(255, 255, 255, 0.03);
    margin-bottom: 0.8rem;
}
.verdict {
    padding: 1rem 1.2rem;
    border-radius: 14px;
    font-size: 1.35rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 0.8rem;
}
.verdict-pos { background: linear-gradient(135deg, #065f46, #10b981); color: white; }
.verdict-neg { background: linear-gradient(135deg, #7f1d1d, #ef4444); color: white; }
.muted { opacity: 0.7; font-size: 0.9rem; }
.kv { margin: 0.25rem 0; }
</style>
"""


def or_no_data(value, fallback=NO_DATA, suffix=""):
    """Show a metadata value, or a clear placeholder when the model file did not record it."""
    if value in (None, "", "неизвестно", "unknown"):
        return fallback
    return f"{value}{suffix}"


st.set_page_config(page_title="Skincare insight", page_icon="💄", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="hero">
        <h1>💄 Skincare insight</h1>
        <p>Review sentiment for skincare products and ingredient-based product similarity.
        Data: Sephora products and skincare reviews (Kaggle).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

versions = available_versions()
if not versions:
    st.error("No model version found. Run `python -m src.train` from the project folder.")
    st.stop()

# ---- sidebar: version selection and comparison ------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Model")
    version = st.selectbox(
        "Model version",
        versions,
        index=versions.index(default_version()),
        format_func=lambda v: VERSION_NAMES.get(v, v),
    )
    info = model_info(version)
    st.markdown(
        f"""
        <div class="card">
            <div class="kv">🧠 <b>Algorithm:</b> {or_no_data(info['selected_model'])}</div>
            <div class="kv">🎚️ <b>Decision threshold:</b> {info['decision_threshold']:.3f}</div>
            <div class="kv">🕒 <b>Trained (UTC):</b> {or_no_data(info['created_utc'], fallback=NO_DATA + ' (v1 was trained before logging)')}</div>
            <div class="kv">🔖 <b>Code (git):</b> {or_no_data(info['code_commit'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if info["log_file"]:
        st.caption(f"Training log: {info['log_file']}")

    st.markdown("## 📊 Version comparison")
    st.caption("Metrics on the test split (163,867 reviews)")
    comparison = pd.DataFrame([model_info(v) for v in versions])
    comparison["Version"] = comparison["version"].map(VERSION_NAMES)
    comparison = comparison.rename(columns={"test_pr_auc": "PR-AUC", "test_f1": "F1"})
    st.dataframe(
        comparison[["Version", "PR-AUC", "F1"]],
        hide_index=True,
        column_config={
            "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            "F1": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    with st.expander("How the model works"):
        st.markdown(
            """
            - **Features:** word TF-IDF (1–2 grams) and, in v2 and v3, character TF-IDF (3–5 grams),
              skin type, product subcategory, log price and review length.
            - **Models (v3):** majority-class baseline, logistic regression, linear SVM,
              Complement Naive Bayes on word TF-IDF and a shallow decision tree on structured features.
              The model is selected by PR-AUC on the validation split.
            - **New in v3:** exclamation count and upper-case ratio are added as features.
            - **Threshold:** in v2 it is tuned on the validation split to maximise F1.
            - **Leakage:** `is_recommended` and `helpfulness` are not used as features.
            """
        )

tab_review, tab_similar = st.tabs(["💬 Review → sentiment", "🧪 Ingredients → similar products"])

# ---- tab 1: review sentiment -----------------------------------------------------------------
with tab_review:
    col_form, col_result = st.columns([3, 2], gap="large")

    with col_form:
        with st.form("review_form", border=False):
            title = st.text_input("Review title", placeholder="e.g. Great hydration")
            text = st.text_area(
                "Review text (the model was trained on English reviews)",
                SAMPLE_REVIEW,
                height=170,
            )
            c1, c2 = st.columns(2)
            with c1:
                skin_type = st.selectbox(
                    "Skin type",
                    list(SKIN_TYPES),
                    format_func=lambda s: SKIN_TYPES[s],
                )
                subcategory = st.selectbox("Product subcategory", SUBCATEGORIES, index=0)
            with c2:
                price = st.slider("Price, USD", 0.0, 300.0, 40.0, 1.0)
            submitted = st.form_submit_button("Score review", type="primary")

    with col_result:
        st.markdown("### Result")
        if not submitted:
            st.markdown(
                '<div class="card muted">Enter a review and press "Score review" '
                "to see the probability of positive sentiment.</div>",
                unsafe_allow_html=True,
            )
        elif len(text.strip()) < 3:
            st.warning("Please enter the review text.")
        else:
            try:
                res = predict_review(text, title, skin_type, price, subcategory, version=version)
            except FileNotFoundError as exc:
                st.error(str(exc))
            else:
                if res["label"] == 1:
                    st.markdown('<div class="verdict verdict-pos">😊 Positive review</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="verdict verdict-neg">😞 Negative review</div>', unsafe_allow_html=True)

                prob = res["positive_probability"]
                if prob is not None:
                    st.metric("Probability of a positive review", f"{prob:.1%}")
                    st.progress(min(max(prob, 0.0), 1.0))
                st.caption(
                    f"Model {VERSION_NAMES.get(res['model_version'], res['model_version'])} · "
                    f"threshold {res['decision_threshold']:.3f} · model score {res['decision_score']:.3f}"
                )

# ---- tab 2: ingredient-based similarity ------------------------------------------------------
with tab_similar:
    col_in, col_out = st.columns([2, 3], gap="large")

    with col_in:
        st.markdown("### Product ingredients")
        ingredients = st.text_area(
            "Ingredients, comma-separated (as in the Sephora catalogue)",
            SAMPLE_INGREDIENTS,
            height=170,
        )
        k = st.slider("How many similar products to show", 3, 20, 5)
        find = st.button("Find similar products", type="primary")
        st.caption("Similarity is the cosine between TF-IDF vectors of ingredient tokens.")

    with col_out:
        st.markdown("### Similar products")
        if not find:
            st.markdown(
                '<div class="card muted">Paste an ingredient list and press "Find similar products".</div>',
                unsafe_allow_html=True,
            )
        elif not ingredients.strip():
            st.warning("Please enter at least one ingredient.")
        else:
            try:
                index = load_index()
                result = index.similar_to_ingredients(ingredients, k=k)
            except FileNotFoundError:
                st.error("Ingredient index not found. Run `python -m src.train` first.")
            else:
                st.dataframe(
                    result[["product_name", "brand_name", "price_usd", "cosine_similarity"]],
                    hide_index=True,
                    column_config={
                        "product_name": st.column_config.TextColumn("Product"),
                        "brand_name": st.column_config.TextColumn("Brand"),
                        "price_usd": st.column_config.NumberColumn("Price, USD", format="$%.2f"),
                        "cosine_similarity": st.column_config.ProgressColumn(
                            "Similarity", min_value=0.0, max_value=1.0, format="%.3f"
                        ),
                    },
                )
