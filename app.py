import streamlit as st
import joblib
import numpy as np
import base64

# --- Function to encode local image as Base64 ---
def get_base64_of_bin_file(bin_file):
    with open(bin_file, "rb") as f:
        return base64.b64encode(f.read()).decode()

# --- Page Config ---
st.set_page_config(
    page_title="Iris Flower Classifier 🌸",
    page_icon="🌺",
    layout="centered"
)

# --- Load background image from local drive ---
img_path = "image.jpg"   # 👈 put your image file in same folder as app.py
bin_str = get_base64_of_bin_file(img_path)

page_bg = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("data:image/png;base64,{bin_str}");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}
[data-testid="stHeader"] {{
    background: rgba(0,0,0,0);
}}
[data-testid="stSidebar"] {{
    background: rgba(255,255,255,0.8);
}}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# --- Load model + target names ---
model = joblib.load("iris_model.joblib")
target_names = joblib.load("target_names.joblib")

# --- Title ---
st.title("🌸 Iris Flower Classifier")
st.write("✨ Predict the species of an Iris flower from its features.")

# --- Input Form ---
st.subheader("📏 Enter flower measurements:")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("🌿 Sepal length (cm)", 0.0, 10.0, 5.1)
    petal_length = st.number_input("🌼 Petal length (cm)", 0.0, 10.0, 1.4)
with col2:
    sepal_width = st.number_input("🌿 Sepal width (cm)", 0.0, 10.0, 3.5)
    petal_width = st.number_input("🌼 Petal width (cm)", 0.0, 10.0, 0.2)

# --- Prediction ---
if st.button("🔮 Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    flower = target_names[prediction]

    st.success(f"🌺 Predicted species: **{flower}**")

    if flower.lower() == "setosa":
        st.balloons()
    elif flower.lower() == "versicolor":
        st.snow()
