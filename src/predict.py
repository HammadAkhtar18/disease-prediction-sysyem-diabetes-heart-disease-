from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import load_artifact, risk_category


@dataclass
class PredictionResult:
    label: int
    probability: float
    category: str
    explanation: list[str]


def load_bundle(model_dir: Path, disease: str) -> dict[str, Any]:
    return load_artifact(model_dir / f"{disease}_bundle.joblib")


def predict_from_input(model_bundle: dict[str, Any], user_data: dict[str, float]) -> PredictionResult:
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    features = model_bundle["feature_names"]
    X = pd.DataFrame([[user_data.get(col, 0) for col in features]], columns=features)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=features)
    label = int(model.predict(X_scaled)[0])
    probability = float(model.predict_proba(X_scaled)[0, 1]) if hasattr(model, "predict_proba") else float(model.decision_function(X_scaled)[0])
    if probability < 0:
        probability = 1 / (1 + np.exp(-probability))
    explanation = [f"{k}: {v}" for k, v in sorted(user_data.items())]
    return PredictionResult(label=label, probability=probability, category=risk_category(probability), explanation=explanation)

