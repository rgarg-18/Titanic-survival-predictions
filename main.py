"""
main.py
-------
End-to-end pipeline for the Titanic Survival Prediction project.

Runs all 5 tasks in order:
  1. Clean missing data (Age, Embarked)
  2. Encode categorical variables (Sex, Class)
  3. Train models: Logistic Regression, Decision Tree, Random Forest
  4. Evaluate with Accuracy, Precision, Recall, ROC-AUC
  5. Identify important features (Gender, Class, Fare)

Usage:
    python main.py
"""
import os

from sklearn.model_selection import train_test_split

from src.preprocessing import load_and_preprocess
from src.train import build_models, train_all
from src.evaluate import (
    evaluate_all,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_model_comparison,
    save_metrics_json,
)
from src.feature_importance import (
    random_forest_importances,
    logistic_regression_coefficients,
    plot_feature_importance,
)

DATA_PATH = "data/train.csv"
RESULTS_DIR = "results"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION — TASK PIPELINE")
    print("=" * 60)

    # Tasks 1 & 2: clean + encode
    print("\n[1/5] Cleaning missing data (Age, Embarked)...")
    print("[2/5] Encoding categorical variables (Sex, Class)...")
    X, y = load_and_preprocess(DATA_PATH)
    print(f"      -> Final feature matrix: {X.shape[0]} rows x {X.shape[1]} columns")
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Task 3: train
    print("\n[3/5] Training Logistic Regression, Decision Tree, Random Forest...")
    models = build_models()
    models = train_all(models, X_train, y_train)

    # Task 4: evaluate
    print("\n[4/5] Evaluating models (Accuracy, Precision, Recall, ROC-AUC)...")
    results = evaluate_all(models, X_test, y_test)
    print("\n" + results.to_string(index=False))

    plot_confusion_matrices(models, X_test, y_test, f"{RESULTS_DIR}/confusion_matrices.png")
    plot_roc_curves(models, X_test, y_test, f"{RESULTS_DIR}/roc_curves.png")
    plot_model_comparison(results, f"{RESULTS_DIR}/model_comparison.png")
    save_metrics_json(results, f"{RESULTS_DIR}/metrics.json")

    # Task 5: feature importance
    print("\n[5/5] Identifying important features (Gender, Class, Fare)...")
    rf_importances = random_forest_importances(models["Random Forest"], feature_names)
    lr_coefs = logistic_regression_coefficients(models["Logistic Regression"], feature_names)

    plot_feature_importance(
        rf_importances, f"{RESULTS_DIR}/feature_importance_rf.png",
        title="Feature Importance — Random Forest",
    )
    plot_feature_importance(
        lr_coefs.rename(columns={"AbsCoefficient": "Importance"}),
        f"{RESULTS_DIR}/feature_importance_lr.png",
        title="Feature Importance — Logistic Regression (|coefficient|)",
    )

    print("\nTop 5 features (Random Forest):")
    print(rf_importances.head(5).to_string(index=False))

    print(f"\nAll plots and metrics saved to '{RESULTS_DIR}/'")
    print("Done.")


if __name__ == "__main__":
    main()
