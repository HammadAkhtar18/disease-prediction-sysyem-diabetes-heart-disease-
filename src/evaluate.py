from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn import metrics

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover
    plt = None
    sns = None


def evaluate_model(model, X_test, y_test) -> dict[str, float]:
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    return {
        "accuracy": metrics.accuracy_score(y_test, y_pred),
        "precision": metrics.precision_score(y_test, y_pred, zero_division=0),
        "recall": metrics.recall_score(y_test, y_pred, zero_division=0),
        "f1": metrics.f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": metrics.roc_auc_score(y_test, y_prob),
    }


def save_confusion_matrix(y_true, y_pred, path: Path, title: str) -> None:
    if plt is None or sns is None:
        return
    cm = metrics.confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_roc_curve(y_true, y_prob, path: Path, title: str) -> None:
    if plt is None:
        return
    fpr, tpr, _ = metrics.roc_curve(y_true, y_prob)
    auc = metrics.auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
