from __future__ import annotations

import sys
from pathlib import Path
import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover
    plt = None
    sns = None

from src.evaluate import evaluate_model, save_confusion_matrix, save_roc_curve
from src.preprocessing import load_diabetes_dataset, load_heart_dataset, preprocess_bundle
from src.utils import DATASETS_DIR, IMAGES_DIR, MODELS_DIR, REPORTS_DIR, ensure_directories, save_artifact


def build_models(random_state: int = 42):
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
            {"C": [0.1, 1, 10], "solver": ["liblinear", "lbfgs"]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=random_state, class_weight="balanced"),
            {"n_estimators": [100, 200], "max_depth": [None, 5, 10]},
        ),
        "svm": (
            SVC(probability=True, class_weight="balanced", random_state=random_state),
            {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
        ),
    }


def fit_and_evaluate(disease: str, bundle, processed):
    X_train, X_test = processed["X_train"], processed["X_test"]
    y_train, y_test = processed["y_train"], processed["y_test"]
    results = []
    best_name = None
    best_score = -1
    best_model = None
    for name, (model, params) in build_models().items():
        search = GridSearchCV(model, {f"model__{k}": v for k, v in params.items()}, cv=5, scoring="roc_auc", n_jobs=-1)
        pipe = Pipeline([("model", model)])
        search = GridSearchCV(pipe, {f"model__{k}": v for k, v in params.items()}, cv=5, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        model_best = search.best_estimator_
        metrics = evaluate_model(model_best, X_test, y_test)
        metrics["model"] = name
        metrics["best_params"] = search.best_params_
        results.append(metrics)
        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name = name
            best_model = model_best
        y_pred = model_best.predict(X_test)
        y_prob = model_best.predict_proba(X_test)[:, 1] if hasattr(model_best, "predict_proba") else y_pred
        save_confusion_matrix(y_test, y_pred, IMAGES_DIR / f"{disease}_{name}_cm.png", f"{disease.title()} - {name}")
        save_roc_curve(y_test, y_prob, IMAGES_DIR / f"{disease}_{name}_roc.png", f"{disease.title()} - {name}")
    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(REPORTS_DIR / f"{disease}_model_comparison.csv", index=False)
    importances = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc")
    importance_df = pd.DataFrame(
        {
            "feature": bundle.feature_names,
            "importance": importances.importances_mean,
            "std": importances.importances_std,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(REPORTS_DIR / f"{disease}_feature_importance.csv", index=False)
    if plt is not None and sns is not None:
        plt.figure(figsize=(10, 5))
        sns.barplot(data=importance_df.head(10), x="importance", y="feature", hue="feature", dodge=False, legend=False, palette="viridis")
        plt.title(f"{disease.title()} Feature Importance")
        plt.tight_layout()
        plt.savefig(IMAGES_DIR / f"{disease}_feature_importance.png", dpi=200)
        plt.close()
    save_artifact(
        {
            "model": best_model,
            "scaler": processed["scaler"],
            "feature_names": bundle.feature_names,
            "disease": disease,
            "metrics": results_df.to_dict(orient="records"),
        },
        MODELS_DIR / f"{disease}_bundle.joblib",
    )
    return results_df, best_name, best_model


def generate_reports(disease: str, results_df: pd.DataFrame) -> None:
    md_table = results_df.to_csv(index=False)
    md = [f"# {disease.title()} Model Comparison Report\n\n", "```csv\n", md_table, "```\n"]
    (REPORTS_DIR / f"{disease}_model_comparison_report.md").write_text("".join(md), encoding="utf-8")
    summary = {
        "disease": disease,
        "best_model": results_df.iloc[0]["model"],
        "best_roc_auc": float(results_df.iloc[0]["roc_auc"]),
    }
    (REPORTS_DIR / f"{disease}_evaluation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def train_disease(disease: str):
    if disease == "diabetes":
        bundle = load_diabetes_dataset(DATASETS_DIR / "diabetes.csv")
    else:
        bundle = load_heart_dataset(DATASETS_DIR / "heart.csv")
    processed = preprocess_bundle(bundle)
    results_df, _, _ = fit_and_evaluate(disease, bundle, processed)
    generate_reports(disease, results_df)
    return results_df


def download_datasets() -> None:
    import requests
    diabetes_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    heart_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    diabetes_path = DATASETS_DIR / "diabetes.csv"
    heart_path = DATASETS_DIR / "heart.csv"
    if not diabetes_path.exists():
        response = requests.get(diabetes_url, timeout=30)
        response.raise_for_status()
        diabetes_path.write_text(response.text, encoding="utf-8")
    if not heart_path.exists():
        response = requests.get(heart_url, timeout=30)
        response.raise_for_status()
        heart_path.write_text(response.text, encoding="utf-8")


def main() -> None:
    ensure_directories()
    download_datasets()
    diabetes_results = train_disease("diabetes")
    heart_results = train_disease("heart")
    summary = pd.concat([diabetes_results.assign(disease="diabetes"), heart_results.assign(disease="heart")])
    summary.to_csv(REPORTS_DIR / "overall_model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
