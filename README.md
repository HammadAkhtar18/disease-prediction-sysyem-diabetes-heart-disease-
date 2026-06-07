# Disease Prediction System Using Machine Learning

An end-to-end semester project that predicts **Diabetes** and **Heart Disease** from patient health inputs using classical machine learning.

## Features

- Separate disease models for Diabetes and Heart Disease
- Data preprocessing with missing value handling, scaling, SMOTE, and outlier treatment
- Model comparison across Logistic Regression, Random Forest, and SVM
- GridSearchCV hyperparameter tuning with 5-fold cross-validation
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix
- Automatic best-model selection and saving with Joblib
- Streamlit dashboard with prediction forms, probability, risk level, and explanation panel
- Reports and charts saved into `reports/` and `images/`

## Project Structure

```text
DiseasePredictionSystem/
├── datasets/
├── notebooks/
├── models/
├── reports/
├── images/
├── app/
│   └── streamlit_app.py
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── requirements.txt
├── README.md
└── main.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Training

```bash
python src/train.py
```

## Run Streamlit App

```bash
streamlit run app/streamlit_app.py
```

## Datasets

- Pima Indians Diabetes Dataset
- UCI Heart Disease Dataset

The project downloads the datasets automatically if they are missing locally.

## Screenshots

Add application screenshots to the `images/` folder and reference them here.

## Future Improvements

- Add SHAP-based interactive explanations for both diseases
- Deploy to cloud platforms such as Streamlit Community Cloud or Hugging Face Spaces
- Add user authentication and history tracking
- Extend the system to more diseases and multi-class risk scoring

## Medical Disclaimer

This project is for educational purposes only. Predictions are not a substitute for professional medical advice.

