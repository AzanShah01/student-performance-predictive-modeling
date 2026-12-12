"""Train and compare models that predict student academic performance.

Predicts ``passed`` (1 = final grade >= 50, 0 = fail) from the sample
dataset in ``data/student_performance.csv``.

Pipeline, as described in the project README:
- Preprocessing with ``ColumnTransformer``: ``StandardScaler`` for numeric
  features and ``OneHotEncoder`` for categorical features.
- Feature engineering: interaction / rate features built from the raw
  columns before the pipeline.
- Models: Logistic Regression and Decision Tree, compared with
  5-fold cross-validation.
- Hyperparameter tuning with ``GridSearchCV`` for both models.
- Model comparison by accuracy, F1 and ROC-AUC, plus a confusion matrix
  plot and feature importances for the best model.

Usage:
    python train.py
    python train.py --data data/student_performance.csv

All results are printed by this script — no accuracy numbers are claimed
anywhere else in the repository.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # No display needed; save figures to files.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RESULTS_DIR = "results"

# Features used by the models. Engineered features are added in
# add_features() and listed here so the pipeline stays explicit.
NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "assignments_completed",
    "study_attendance_interaction",
    "assignments_rate",
    "previous_score_x_attendance",
]
CATEGORICAL_FEATURES = ["parental_education", "extracurricular"]


def add_features(df):
    """Feature engineering: interaction and rate features.

    - study_attendance_interaction: study hours weighted by attendance.
    - assignments_rate: fraction of assignments completed (0–1).
    - previous_score_x_attendance: previous score weighted by attendance.
    """
    df = df.copy()
    df["study_attendance_interaction"] = (
        df["study_hours_per_week"] * df["attendance_pct"] / 100.0)
    df["assignments_rate"] = df["assignments_completed"] / 10.0
    df["previous_score_x_attendance"] = (
        df["previous_score"] * df["attendance_pct"] / 100.0)
    return df


def build_preprocessor():
    """ColumnTransformer: scale numerics, one-hot encode categoricals."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def evaluate_model(name, model, X, y, cv):
    """Cross-validate a model and return mean accuracy / F1 / ROC-AUC."""
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
    result = {metric: float(np.mean(scores[f"test_{metric}"]))
              for metric in scoring}
    print(f"\n{name} — 5-fold CV (mean):")
    for metric, value in result.items():
        print(f"  {metric}: {value:.4f}")
    return result


def plot_confusion_matrix(y_true, y_pred, path, title):
    """Save a confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=14)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {path}")


def plot_feature_importances(model, path):
    """Save a feature-importance plot for a fitted tree-based pipeline.

    Returns None when the model has no ``feature_importances_``.
    """
    tree = model.named_steps["model"]
    if not hasattr(tree, "feature_importances_"):
        return None
    names = model.named_steps["preprocess"].get_feature_names_out()
    importances = tree.feature_importances_
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([names[i] for i in order][::-1],
            importances[order][::-1])
    ax.set_title("Feature importances — Decision Tree")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Feature importances saved to {path}")
    return dict(zip(names, importances))


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare student performance models.")
    parser.add_argument("--data", default="data/student_performance.csv",
                        help="Input CSV path.")
    parser.add_argument("--output-dir", default=RESULTS_DIR,
                        help="Directory for plots and the comparison CSV.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    df = add_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["passed"]
    print(f"Loaded {len(df)} rows from {args.data}")
    print(f"Pass rate: {y.mean():.1%}  (target: passed, 1 = final grade >= 50)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- Model definitions + hyperparameter grids ---
    candidates = {
        "Logistic Regression": (
            Pipeline([
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000,
                                            random_state=42)),
            ]),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            Pipeline([
                ("preprocess", build_preprocessor()),
                ("model", DecisionTreeClassifier(random_state=42)),
            ]),
            {"model__max_depth": [3, 5, 10, None],
             "model__min_samples_split": [2, 5, 10]},
        ),
    }

    comparison_rows = []
    tuned_estimators = {}
    best = {"name": None, "accuracy": -1.0, "model": None, "params": None}

    for name, (pipeline, param_grid) in candidates.items():
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        # Baseline cross-validation before tuning.
        baseline = evaluate_model(f"{name} (baseline)", pipeline, X, y, cv)

        # Hyperparameter tuning with GridSearchCV.
        search = GridSearchCV(pipeline, param_grid, cv=cv, scoring="accuracy")
        search.fit(X, y)
        tuned_estimators[name] = search.best_estimator_
        print(f"Best parameters: {search.best_params_}")
        print(f"Best CV accuracy: {search.best_score_:.4f}")

        tuned = evaluate_model(f"{name} (tuned)", search.best_estimator_, X, y, cv)
        comparison_rows.append({
            "model": name,
            "best_params": str(search.best_params_),
            "cv_accuracy": tuned["accuracy"],
            "cv_f1": tuned["f1"],
            "cv_roc_auc": tuned["roc_auc"],
            "baseline_cv_accuracy": baseline["accuracy"],
        })
        if tuned["accuracy"] > best["accuracy"]:
            best.update({"name": name, "accuracy": tuned["accuracy"],
                         "model": search.best_estimator_,
                         "params": search.best_params_})

    # --- Model comparison table ---
    comparison = pd.DataFrame(comparison_rows)
    comparison_path = os.path.join(args.output_dir, "model_comparison.csv")
    comparison.to_csv(comparison_path, index=False)
    print(f"\n{'=' * 60}\nModel comparison (tuned, 5-fold CV):")
    print(comparison.to_string(index=False))
    print(f"Comparison saved to {comparison_path}")

    # --- Best model: full-fit report, confusion matrix, importances ---
    print(f"\nBest model by CV accuracy: {best['name']} "
          f"({best['accuracy']:.4f}) — {best['params']}")
    y_pred = best["model"].predict(X)
    print("\nClassification report (best model, fitted on all data):")
    print(classification_report(y, y_pred, target_names=["Fail", "Pass"]))
    if hasattr(best["model"].named_steps["model"], "predict_proba"):
        y_proba = best["model"].predict_proba(X)[:, 1]
        print(f"ROC-AUC (best model, all data): "
              f"{roc_auc_score(y, y_proba):.4f}")

    plot_confusion_matrix(
        y, y_pred,
        os.path.join(args.output_dir, "confusion_matrix.png"),
        f"Confusion matrix — {best['name']}")
    # Feature importances come from the Decision Tree (the best model,
    # Logistic Regression, has coefficients, not importances), so plot
    # the tuned tree's importances even when it is not the best model.
    plot_feature_importances(
        tuned_estimators["Decision Tree"],
        os.path.join(args.output_dir, "feature_importances.png"))


if __name__ == "__main__":
    main()
