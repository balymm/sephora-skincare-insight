"""Streamlit demo: check how positive a review sounds and find products with similar ingredients.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.predict import predict_review  # noqa: E402
from src.recommend import load_index  # noqa: E402

st.set_page_config(page_title="Skincare insight", page_icon="💄", layout="wide")
st.title("💄 Skincare insight")
st.caption("Тональность отзыва и похожие средства по составу. Данные: Sephora products and skincare reviews (Kaggle).")

tab_review, tab_similar = st.tabs(["Отзыв → тональность", "Состав → похожие средства"])

with tab_review:
    col_in, col_out = st.columns([3, 2])
    with col_in:
        title = st.text_input("Заголовок отзыва", "")
        text = st.text_area("Текст отзыва", "This moisturizer is lightweight and my dry skin feels hydrated all day.", height=160)
        skin_type = st.selectbox("Тип кожи", ["unknown", "dry", "oily", "combination", "normal", "sensitive"])
        price = st.slider("Цена, USD", 0.0, 300.0, 40.0, 1.0)
        category = st.text_input("Категория", "Moisturizers")
        run = st.button("Оценить отзыв", type="primary")
    with col_out:
        if run:
            if len(text.strip()) < 3:
                st.warning("Введите текст отзыва.")
            else:
                try:
                    res = predict_review(text, title, skin_type, price, category)
                    st.metric("Вероятность положительного отзыва", f"{res['positive_probability']:.0%}"
                              if res["positive_probability"] is not None else "—")
                    if res["label"] == 1:
                        st.success("Положительный отзыв")
                    else:
                        st.error("Отрицательный отзыв")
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
