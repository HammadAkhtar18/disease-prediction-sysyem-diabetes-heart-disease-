from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_bundle, predict_from_input
from src.utils import BASE_DIR, MODELS_DIR, REPORTS_DIR


st.set_page_config(page_title="Disease Prediction System", layout="wide")


@st.cache_resource
def load_models():
    return {
        "diabetes": load_bundle(MODELS_DIR, "diabetes"),
        "heart": load_bundle(MODELS_DIR, "heart"),
    }


def diabetes_form():
    return {
        "Pregnancies": st.number_input("Pregnancies", min_value=0, max_value=20, value=1),
        "Glucose": st.number_input("Glucose", min_value=0, max_value=250, value=120),
        "BloodPressure": st.number_input("Blood Pressure", min_value=0, max_value=200, value=72),
        "SkinThickness": st.number_input("Skin Thickness", min_value=0, max_value=100, value=20),
        "Insulin": st.number_input("Insulin", min_value=0, max_value=900, value=79),
        "BMI": st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0),
        "DiabetesPedigreeFunction": st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5),
        "Age": st.number_input("Age", min_value=1, max_value=120, value=33),
    }


def heart_form():
    return {
        "age": st.number_input("Age", min_value=1, max_value=120, value=55),
        "sex": st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male"),
        "cp": st.selectbox("Chest Pain Type", [0, 1, 2, 3]),
        "trestbps": st.number_input("Resting BP", min_value=50, max_value=250, value=130),
        "chol": st.number_input("Cholesterol", min_value=50, max_value=700, value=250),
        "fbs": st.selectbox("Fasting Blood Sugar", [0, 1], format_func=lambda x: "False" if x == 0 else "True"),
        "restecg": st.selectbox("ECG Results", [0, 1, 2]),
        "thalach": st.number_input("Maximum Heart Rate", min_value=50, max_value=250, value=150),
        "exang": st.selectbox("Exercise Induced Angina", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes"),
        "oldpeak": st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0),
        "slope": st.selectbox("Slope", [0, 1, 2]),
        "ca": st.number_input("Number of Major Vessels", min_value=0, max_value=4, value=0),
        "thal": st.number_input("Thal", min_value=0, max_value=3, value=2),
    }


st.title("Disease Prediction System Using Machine Learning")
models = load_models()
tab1, tab2 = st.tabs(["Home", "Disease Prediction"])

with tab1:
    st.write("This project predicts diabetes and heart disease using classical machine learning models.")
    st.subheader("Dataset Information")
    st.write("- Pima Indians Diabetes Dataset")
    st.write("- UCI Heart Disease Dataset")
    st.subheader("Model Performance Summary")
    summary_path = REPORTS_DIR / "overall_model_comparison.csv"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path).sort_values(["disease", "roc_auc"], ascending=[True, False]))
    else:
        st.info("Run `python src/train.py` to generate model comparison reports.")
    if (REPORTS_DIR / "diabetes_evaluation_report.json").exists():
        st.caption("Trained models are saved in the `models/` folder.")

with tab2:
    disease = st.selectbox("Select Disease", ["diabetes", "heart"])
    if disease == "diabetes":
        data = diabetes_form()
    else:
        data = heart_form()
    if st.button("Predict"):
        result = predict_from_input(models[disease], data)
        st.success(f"Prediction: {'Positive' if result.label == 1 else 'Negative'}")
        st.metric("Probability", f"{result.probability:.2%}")
        st.metric("Risk Category", result.category)
        st.write("### Explanation Panel")
        st.write("\n".join(result.explanation))

st.caption("Educational project only. Not medical advice.")
