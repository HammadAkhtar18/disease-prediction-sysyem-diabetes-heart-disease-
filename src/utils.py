from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
IMAGES_DIR = BASE_DIR / "images"


def ensure_directories() -> None:
    for path in [DATASETS_DIR, MODELS_DIR, REPORTS_DIR, IMAGES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_artifact(obj: Any, path: Path) -> None:
    joblib.dump(obj, path)


def load_artifact(path: Path) -> Any:
    return joblib.load(path)


def download_file(url: str, path: Path, timeout: int = 30) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def risk_category(probability: float) -> str:
    if probability < 0.35:
        return "Low"
    if probability < 0.7:
        return "Moderate"
    return "High"


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def impute_median(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(df.median(numeric_only=True))


def detect_iqr_outliers(df: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask |= (df[col] < lower) | (df[col] > upper)
    return mask


def clip_outliers(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    result = df.copy()
    for col in columns:
        q1 = result[col].quantile(0.25)
        q3 = result[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        result[col] = result[col].clip(lower, upper)
    return result

