"""
train.py
--------
Task 3: Train models: Logistic Regression, Decision Tree, Random Forest.

Each model is wrapped in a scikit-learn Pipeline so that feature scaling
(needed for Logistic Regression, harmless for tree models) is applied
consistently and without leaking information from the test set.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=5,
                                            random_state=random_state)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=7,
                                            min_samples_leaf=3,
                                            random_state=random_state)),
        ]),
    }
    return models


def train_all(models: dict[str, Pipeline], X_train, y_train) -> dict[str, Pipeline]:
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
    return models
