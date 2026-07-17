"""
preprocessing.py
-----------------
Task 1: Clean missing data (Age, Embarked)
Task 2: Encode categorical variables (Sex, Class)

Design notes:
- Age is imputed using the median Age *within each (Sex, Pclass) group* rather
  than a single global median — this captures the fact that age distributions
  differ meaningfully across passenger class and sex, and is a well-known
  improvement over naive median imputation on this dataset.
- Embarked (only 2 missing values) is imputed with the mode.
- Cabin is mostly missing (~77%), so instead of dropping it we engineer a
  binary `HasCabin` feature, which turns out to be informative.
- Sex and Embarked are label/one-hot encoded. Pclass is already ordinal/numeric
  but we also keep it as a categorical signal for tree-based models.
- A `FamilySize` and `IsAlone` feature is engineered from SibSp + Parch, and a
  `Title` feature is extracted from the passenger's Name — both are classic,
  high-value engineered features for this dataset.
"""
from __future__ import annotations

import pandas as pd


DROP_COLS = ["PassengerId", "Name", "Ticket", "Cabin"]


def extract_title(name: str) -> str:
    title = name.split(",")[1].split(".")[0].strip() if "," in name else "Other"
    rare = {"Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev",
            "Sir", "Jonkheer", "Dona"}
    if title in rare:
        return "Rare"
    if title in {"Mlle", "Ms"}:
        return "Miss"
    if title == "Mme":
        return "Mrs"
    if title not in {"Mr", "Mrs", "Miss", "Master"}:
        return "Other"
    return title


def clean_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """Task 1: Clean missing data (Age, Embarked)."""
    df = df.copy()

    # Embarked: impute with mode (only ~2 missing values)
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Age: impute with median Age within each (Sex, Pclass) group
    df["Age"] = df.groupby(["Sex", "Pclass"])["Age"].transform(
        lambda s: s.fillna(s.median())
    )
    df["Age"] = df["Age"].fillna(df["Age"].median())  # safety net

    # Cabin: too sparse (~77% missing) to impute meaningfully -> binary flag
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Task 2: Encode categorical variables (Sex, Class) + engineered categoricals."""
    df = df.copy()

    # Sex -> binary encoding
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # Pclass ("Class") kept numeric/ordinal (1,2,3) — already model-ready,
    # but we also one-hot encode Embarked and Title since they're nominal.
    df = pd.get_dummies(df, columns=["Embarked", "Title"], prefix=["Embarked", "Title"])

    return df


def preprocess(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing pipeline: clean -> engineer -> encode -> drop unused."""
    df = clean_missing_data(raw_df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    # Ensure all remaining columns are numeric (bool -> int)
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    return df


def load_and_preprocess(csv_path: str) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(csv_path)
    processed = preprocess(raw)
    y = processed.pop("Survived")
    X = processed
    return X, y
