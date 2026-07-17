"""
feature_importance.py
----------------------
Task 5: Identify important features (Gender, Class, Fare).

Pulls feature importances from the Random Forest (impurity-based) and
coefficients from Logistic Regression (magnitude-based, on standardized
features so coefficients are comparable) and plots both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def random_forest_importances(rf_pipeline, feature_names) -> pd.DataFrame:
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)


def logistic_regression_coefficients(lr_pipeline, feature_names) -> pd.DataFrame:
    coefs = lr_pipeline.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
    df["AbsCoefficient"] = df["Coefficient"].abs()
    return df.sort_values("AbsCoefficient", ascending=False).reset_index(drop=True)


def plot_feature_importance(importance_df: pd.DataFrame, save_path: str,
                             title: str = "Feature Importance (Random Forest)",
                             top_n: int = 12):
    top = importance_df.head(top_n).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["Feature"], top["Importance"], color="#3b6fd6")
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
