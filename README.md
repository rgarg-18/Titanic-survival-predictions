# 🚢 Titanic Survival Prediction (Classification)

A complete, end-to-end machine learning project predicting passenger survival
on the Titanic — built as Project 4 of a Data Scientist Trainee Program.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Project Tasks

This project implements the full classification workflow:

1. **Clean missing data** (`Age`, `Embarked`)
2. **Encode categorical variables** (`Sex`, `Pclass`)
3. **Train models**: Logistic Regression, Decision Tree, Random Forest
4. **Evaluate** with Accuracy, Precision, Recall, ROC-AUC
5. **Identify important features** (Gender, Class, Fare)

## 📁 Repository Structure

```
titanic-survival-prediction/
├── data/
│   └── train.csv               # Titanic passenger data
├── src/
│   ├── preprocessing.py        # Missing-value handling + encoding + feature engineering
│   ├── train.py                # Model definitions & training
│   ├── evaluate.py             # Metrics + evaluation plots
│   └── feature_importance.py   # Feature importance extraction & plotting
├── notebooks/
│   └── titanic_eda_modeling.ipynb   # Full EDA + modeling walkthrough
├── results/                    # Generated plots & metrics (created on run)
├── main.py                     # Run the entire pipeline end-to-end
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction
pip install -r requirements.txt
```

> **Using the real Kaggle dataset:** `data/train.csv` in this repo is a
> synthetic dataset generated to match the statistical properties of the
> official [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic/data)
> (same 12 columns, same missingness pattern, same rough survival
> correlations). To reproduce results on the real data, download `train.csv`
> from Kaggle and drop it into `data/` — no code changes needed.

## ▶️ Run the Pipeline

```bash
python main.py
```

This runs all 5 tasks in order and writes plots + a metrics JSON to `results/`.

Or open the notebook for the full exploratory walkthrough:

```bash
jupyter notebook notebooks/titanic_eda_modeling.ipynb
```

## 🧹 Task 1 & 2 — Cleaning & Encoding

- **Age**: imputed using the median age *within each (Sex, Pclass) group*,
  rather than a single global median — age distributions differ meaningfully
  across class and sex on this dataset.
- **Embarked**: only 2 missing values, imputed with the mode.
- **Cabin**: ~77% missing — instead of dropping the column outright, it's
  converted into a binary `HasCabin` feature (having a recorded cabin
  correlates with class/fare and turns out to be informative).
- **Sex**: binary-encoded (`male` → 0, `female` → 1).
- **Pclass**: kept as its natural ordinal encoding (1st/2nd/3rd).
- **Embarked / Title**: one-hot encoded.
- Engineered extras: `Title` (extracted from `Name`), `FamilySize`,
  `IsAlone`.

## 🤖 Task 3 — Models

Three classifiers, each wrapped in a `sklearn.Pipeline` (with feature scaling
for Logistic Regression):

| Model | Notes |
|---|---|
| Logistic Regression | `max_iter=1000`, standardized features |
| Decision Tree | `max_depth=5`, `min_samples_leaf=5` (regularized to reduce overfitting) |
| Random Forest | 300 trees, `max_depth=7`, `min_samples_leaf=3` |

## 📊 Task 4 — Evaluation Results

*(on an 80/20 stratified train/test split; results below are from the
included synthetic dataset — see `results/metrics.json` for the latest run)*

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.788 | 0.845 | 0.628 | 0.721 | **0.827** |
| Random Forest | 0.771 | 0.825 | 0.603 | 0.696 | 0.782 |
| Decision Tree | 0.721 | 0.733 | 0.564 | 0.638 | 0.730 |

![Model Comparison](results/model_comparison.png)
![Confusion Matrices](results/confusion_matrices.png)
![ROC Curves](results/roc_curves.png)

## ⭐ Task 5 — Feature Importance

Top predictors of survival, consistent with the historical record
("women and children first," and wealth/class strongly shaping evacuation
access):

![Feature Importance](results/feature_importance_rf.png)

1. **Sex** — the single strongest predictor by a wide margin
2. **Fare** / **Pclass** — proxies for socioeconomic status
3. **Age** — children had modestly better odds
4. **Title** (`Mr.` vs `Mrs.`/`Miss.`/`Master.`) — reinforces the Sex/Age signal

## 🛠️ Tech Stack

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn`

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
