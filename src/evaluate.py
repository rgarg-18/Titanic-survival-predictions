"""
evaluate.py
-----------
Task 4: Evaluate with Accuracy, Precision, Recall, ROC-AUC.

Produces a metrics table plus confusion-matrix and ROC-curve plots for every
trained model, so results can be compared side by side.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


def evaluate_model(name, pipe, X_test, y_test) -> dict:
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4),
    }


def evaluate_all(models: dict, X_test, y_test) -> pd.DataFrame:
    rows = [evaluate_model(name, pipe, X_test, y_test) for name, pipe in models.items()]
    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    return results


def plot_confusion_matrices(models: dict, X_test, y_test, save_path: str):
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.2))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, pipe) in zip(axes, models.items()):
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Died", "Survived"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Died", "Survived"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black",
                         fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(models: dict, X_test, y_test, save_path: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, pipe in models.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, save_path: str):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(results))
    width = 0.15
    for i, m in enumerate(metrics):
        ax.bar([p + i * width for p in x], results[m], width=width, label=m)
    ax.set_xticks([p + width * 2 for p in x])
    ax.set_xticklabels(results["Model"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison Across Metrics")
    ax.legend(loc="lower right", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_metrics_json(results: pd.DataFrame, save_path: str):
    with open(save_path, "w") as f:
        json.dump(results.to_dict(orient="records"), f, indent=2)
