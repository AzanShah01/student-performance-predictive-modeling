"""Tests for the student performance project.

Run with:  pytest tests/ -v
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

from train import add_features, build_preprocessor  # noqa: E402
from generate_data import generate  # noqa: E402


def test_generate_data_is_deterministic():
    df1 = generate(rows=100, seed=42)
    df2 = generate(rows=100, seed=42)
    assert len(df1) == 100
    pd.testing.assert_frame_equal(df1, df2)


def test_dataset_columns_and_target():
    df = generate(rows=100, seed=42)
    assert set(df.columns) == {
        "study_hours_per_week", "attendance_pct", "previous_score",
        "sleep_hours", "assignments_completed", "parental_education",
        "extracurricular", "final_grade", "passed",
    }
    assert df["passed"].isin([0, 1]).all()
    assert df.isna().sum().sum() == 0
    # passed must agree with final_grade >= 50
    assert ((df["final_grade"] >= 50).astype(int) == df["passed"]).all()


def test_add_features():
    df = generate(rows=50, seed=42)
    out = add_features(df)
    assert "study_attendance_interaction" in out.columns
    assert "assignments_rate" in out.columns
    assert "previous_score_x_attendance" in out.columns
    assert (out["assignments_rate"] >= 0).all()
    assert (out["assignments_rate"] <= 1).all()
    # First row: study hours * attendance / 100
    row = out.iloc[0]
    assert row["study_attendance_interaction"] == pytest.approx(
        row["study_hours_per_week"] * row["attendance_pct"] / 100.0)


def test_pipeline_trains_on_small_sample():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    df = add_features(generate(rows=80, seed=42))
    features = [
        "study_hours_per_week", "attendance_pct", "previous_score",
        "sleep_hours", "assignments_completed",
        "study_attendance_interaction", "assignments_rate",
        "previous_score_x_attendance", "parental_education",
        "extracurricular",
    ]
    X, y = df[features], df["passed"]
    for model in (LogisticRegression(max_iter=1000),
                  DecisionTreeClassifier(random_state=42)):
        pipe = Pipeline([("preprocess", build_preprocessor()),
                         ("model", model)])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(y)
        assert set(preds.tolist()) <= {0, 1}
        assert pipe.score(X, y) > 0.5
