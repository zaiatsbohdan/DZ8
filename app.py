import streamlit as st
from PIL import Image, UnidentifiedImageError
from transformers import pipeline

MODEL_ID = "google/vit-base-patch16-224"

UA_LABELS = {
    "Egyptian cat": "Єгипетський кіт",
    "tabby, tabby cat": "Смугастий кіт",
    "tiger cat": "Тигровий кіт",
    "Persian cat": "Перський кіт",
    "golden retriever": "Золотистий ретривер",
    "Labrador retriever": "Лабрадор",
    "German shepherd, German shepherd dog, German police dog, alsatian": "Німецька вівчарка",
    "Siberian husky": "Сибірський хаскі",
    "sports car, sport car": "Спортивне авто",
    "laptop, laptop computer": "Ноутбук",
    "espresso": "Еспресо",
    "cup": "Чашка",
    "pizza, pizza pie": "Піца",
    "cheeseburger": "Чизбургер",
    "banana": "Банан",
    "lemon": "Лимон",
    "orange": "Апельсин",
    "strawberry": "Полуниця",
    "giant panda, panda, panda bear, coon bear, Ailuropoda melanoleuca": "Велика панда",
}

st.set_page_config(page_title="Класифікація зображень (ViT)")

@st.cache_resource
def get_classifier():
    return pipeline("image-classification", model=MODEL_ID)

st.title("🔍 Класифікатор зображень")
st.caption(f"Модель: **{MODEL_ID}** (Hugging Face Transformers)")

with st.sidebar:
    st.header("Налаштування")
    top_k = st.slider("Кількість результатів (Top-K)", 1, 10, 3)
    threshold = st.slider("Поріг упевненості (%)", 0, 90, 5, step=5)

file = st.file_uploader("Завантажте фото (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if file:
    try:
        img = Image.open(file)
        img.verify()
        file.seek(0)
        img = Image.open(file).convert("RGB")
        st.image(img, use_container_width=True)

        if st.button("Розпізнати", type="primary"):
            with st.spinner("Аналізую..."):
                preds = get_classifier()(img, top_k=top_k)

            st.subheader("Результати:")
            shown = 0
            for p in preds:
                score = p["score"] * 100
                if score >= threshold:
                    shown += 1
                    raw = p["label"]
                    name = UA_LABELS.get(raw, raw.split(",")[0].capitalize())
                    st.write(f"**{name}** — {score:.2f}%")
                    st.progress(min(float(p["score"]), 1.0))

            if shown == 0:
                st.warning("Нічого не знайдено вище заданого порогу впевненості.")

    except UnidentifiedImageError:
        st.error("Файл пошкоджений або не є зображенням.")
    except Exception as e:
        st.error(f"Помилка обробки файлу: {e}")
