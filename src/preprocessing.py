from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
except Exception:  # pragma: no cover
    SMOTE = None

from src.utils import clip_outliers, impute_median, safe_numeric


@dataclass
class DatasetBundle:
    name: str
    features: pd.DataFrame
    target: pd.Series
    feature_names: list[str]
    target_name: str


def load_diabetes_dataset(path: Path) -> DatasetBundle:
    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]
    df = pd.read_csv(path, names=columns, header=None)
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_as_missing:
        df[col] = df[col].replace(0, np.nan)
    feature_cols = columns[:-1]
    df[feature_cols] = impute_median(df[feature_cols])
    df[feature_cols] = clip_outliers(df[feature_cols], feature_cols)
    return DatasetBundle("diabetes", df[feature_cols], df["Outcome"].astype(int), feature_cols, "Outcome")


def load_heart_dataset(path: Path) -> DatasetBundle:
    columns = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "target",
    ]
    df = pd.read_csv(path)
    if len(df.columns) != len(columns):
        df = pd.read_csv(path, names=columns, header=None, na_values="?")
    else:
        df.columns = columns
    df = df.replace("?", np.nan)
    for col in df.columns:
        df[col] = safe_numeric(df[col])
    df = impute_median(df)
    df["target"] = (df["target"] > 0).astype(int)
    feature_cols = columns[:-1]
    df[feature_cols] = clip_outliers(df[feature_cols], feature_cols)
    return DatasetBundle("heart", df[feature_cols], df["target"].astype(int), feature_cols, "target")


def preprocess_bundle(bundle: DatasetBundle, test_size: float = 0.2, random_state: int = 42):
    X_train, X_test, y_train, y_test = train_test_split(
        bundle.features,
        bundle.target,
        test_size=test_size,
        random_state=random_state,
        stratify=bundle.target,
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=bundle.feature_names, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=bundle.feature_names, index=X_test.index)
    if SMOTE is not None and y_train.nunique() > 1:
        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
        X_res = pd.DataFrame(X_res, columns=bundle.feature_names)
        y_res = pd.Series(y_res, name=bundle.target_name)
    else:
        X_res, y_res = X_train_scaled, y_train.reset_index(drop=True)
    return {
        "X_train": X_res,
        "X_test": X_test_scaled,
        "y_train": y_res,
        "y_test": y_test.reset_index(drop=True),
        "scaler": scaler,
    }
