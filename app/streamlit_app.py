"""Streamlit demo: check how positive a review sounds and find products with similar ingredients.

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

st.set_page_config(page_title="Skincare insight", page_icon="💄", layout="wide")
st.title("💄 Skincare insight")
st.caption("Тональность отзыва и похожие средства по составу. Данные: Sephora products and skincare reviews (Kaggle).")

versions = available_versions()
if not versions:
    st.error("Ни одна версия модели не найдена. Выполните `python -m src.train` в папке проекта.")
    st.stop()

# ---- sidebar: version selection and comparison -------------------------------------------
with st.sidebar:
    st.header("Модель")
    version = st.selectbox("Версия", versions, index=versions.index(default_version()))
    info = model_info(version)
    st.write(f"**Выбрана модель:** {info['selected_model']}")
    st.write(f"**Порог решения:** {info['decision_threshold']:.3f}")
    st.write(f"**Обучена (UTC):** {info['created_utc']}")
    st.write(f"**Код (git):** {info['code_commit']}")
    if info["log_file"]:
        st.caption(f"Лог: {info['log_file']}")

    st.subheader("Сравнение версий (тест)")
    comparison = pd.DataFrame([model_info(v) for v in versions])[["version", "test_pr_auc", "test_f1"]]
    st.dataframe(comparison.set_index("version").round(4))

tab_review, tab_similar = st.tabs(["Отзыв → тональность", "Состав → похожие средства"])

with tab_review:
    col_in, col_out = st.columns([3, 2])
    with col_in:
        title = st.text_input("Заголовок отзыва", "")
        text = st.text_area(
            "Текст отзыва",
            "This moisturizer is lightweight and my dry skin feels hydrated all day.",
            height=160,
        )
        skin_type = st.selectbox("Тип кожи", ["unknown", "dry", "oily", "combination", "normal", "sensitive"])
        price = st.slider("Цена, USD", 0.0, 300.0, 40.0, 1.0)
        category = st.text_input("Подкатегория (например, Moisturizers, Cleansers, Treatments)", "Moisturizers")
        run = st.button("Оценить отзыв", type="primary")
    with col_out:
        if run:
            if len(text.strip()) < 3:
                st.warning("Введите текст отзыва.")
            else:
                try:
                    res = predict_review(text, title, skin_type, price, category, version=version)
                    st.metric(
                        "Вероятность положительного отзыва",
                        f"{res['positive_probability']:.0%}" if res["positive_probability"] is not None else "—",
                    )
                    if res["label"] == 1:
                        st.success("Положительный отзыв")
                    else:
                        st.error("Отрицательный отзыв")
                    st.caption(
                        f"Модель {res['model_version']}, порог {res['decision_threshold']:.3f}, "
                        f"оценка {res['decision_score']:.3f}"
                    )
                except FileNotFoundError as exc:
                    st.error(str(exc))

with tab_similar:
    ingredients = st.text_area(
        "Состав (через запятую)",
        "Water, Glycerin, Niacinamide, Dimethicone, Butylene Glycol, Panthenol",
        height=120,
    )
    k = st.slider("Сколько похожих средств показать", 3, 20, 5)
    if st.button("Найти похожие"):
        try:
            index = load_index()
            st.dataframe(index.similar_to_ingredients(ingredients, k=k))
        except FileNotFoundError:
            st.error("Индекс не найден. Сначала выполните `python -m src.train`.")
