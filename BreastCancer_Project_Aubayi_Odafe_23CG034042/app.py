# app.py
import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Breast Cancer Prediction (Educational)", page_icon="🧬", layout="centered")

st.title("🧬 Breast Cancer Prediction System (Educational)")
st.caption("⚠️ This app is strictly for educational purposes and **NOT** a medical diagnostic tool.")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "breast_cancer_model.pkl")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Run: python model/model_development.py to generate breast_cancer_model.pkl"
        )
    payload = joblib.load(MODEL_PATH)
    return payload["pipeline"], payload["selected_features"], payload["label_mapping"]

pipeline, selected_features, label_mapping = load_model()

st.subheader("Enter Tumor Feature Values")

# Reasonable defaults (you can adjust)
defaults = {
    "radius_mean": 14.0,
    "texture_mean": 19.0,
    "perimeter_mean": 90.0,
    "area_mean": 600.0,
    "concavity_mean": 0.08
}

cols = st.columns(2)
inputs = {}

with cols[0]:
    inputs["radius_mean"] = st.number_input("radius_mean", value=float(defaults["radius_mean"]), min_value=0.0, step=0.1)
    inputs["texture_mean"] = st.number_input("texture_mean", value=float(defaults["texture_mean"]), min_value=0.0, step=0.1)
    inputs["perimeter_mean"] = st.number_input("perimeter_mean", value=float(defaults["perimeter_mean"]), min_value=0.0, step=0.1)

with cols[1]:
    inputs["area_mean"] = st.number_input("area_mean", value=float(defaults["area_mean"]), min_value=0.0, step=1.0)
    inputs["concavity_mean"] = st.number_input("concavity_mean", value=float(defaults["concavity_mean"]), min_value=0.0, step=0.01, format="%.3f")

# Build model input in correct order
x = np.array([[inputs[f] for f in selected_features]], dtype=float)

if st.button("Predict", type="primary"):
    pred_class = int(pipeline.predict(x)[0])
    pred_label = label_mapping[pred_class]

    # Probability (SVC probability=True)
    proba = pipeline.predict_proba(x)[0]
    # label_mapping is based on LabelEncoder classes order
    # We display probability for predicted label:
    predicted_prob = float(proba[pred_class])

    st.success(f"Prediction: **{pred_label}**")
    st.info(f"Confidence (model probability): **{predicted_prob:.2%}**")

    st.markdown("---")
    st.write("**Disclaimer:** This is a student project. Do not use for real medical decisions.")
