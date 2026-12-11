"""Generate a deterministic sample student dataset (500 rows).

The dataset is synthetic — it is included so the training script can be
run end to end without any private student records. It is generated with a
fixed seed (42), so running this script always produces the same CSV.

Features:
    study_hours_per_week  Hours spent studying per week (0–35).
    attendance_pct        Class attendance, percent (50–100).
    previous_score        Previous exam score, out of 100.
    sleep_hours           Average sleep per night (4–10).
    assignments_completed Assignments completed, out of 10.
    parental_education    Highest parental education level.
    extracurricular       Whether the student takes part in
                          extracurricular activities (Yes/No).

Targets:
    final_grade           Final grade, out of 100.
    passed                1 if final_grade >= 50, else 0.

Usage:
    python data/generate_data.py
    python data/generate_data.py --rows 500 --output data/student_performance.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate(rows=500, seed=RANDOM_SEED):
    """Generate ``rows`` synthetic student records."""
    rng = np.random.default_rng(seed)

    study_hours = np.clip(rng.normal(15, 7, rows), 0, 35).round(1)
    attendance = np.clip(rng.normal(82, 11, rows), 50, 100).round(1)
    previous_score = np.clip(rng.normal(62, 15, rows), 20, 98).round(1)
    sleep_hours = np.clip(rng.normal(7, 1.2, rows), 4, 10).round(1)
    assignments = rng.integers(0, 11, rows)
    parental_education = rng.choice(
        ["High School", "Bachelor's", "Master's", "PhD"],
        size=rows, p=[0.35, 0.35, 0.20, 0.10])
    extracurricular = rng.choice(["Yes", "No"], size=rows, p=[0.45, 0.55])

    # Realistic, deliberately imperfect relationships: previous performance
    # matters most, then study time, attendance and assignments; sleep
    # helps up to a point; parental education adds a small boost.
    education_boost = pd.Series(parental_education).map(
        {"High School": 0.0, "Bachelor's": 3.0, "Master's": 5.0,
         "PhD": 6.0}).to_numpy()
    sleep_effect = -0.8 * (sleep_hours - 7.5) ** 2 + 5.0
    extra_boost = np.where(extracurricular == "Yes", 1.5, 0.0)

    grade = (
        0.45 * previous_score
        + 1.1 * study_hours
        + 0.25 * attendance
        + 0.8 * assignments
        + sleep_effect
        + education_boost
        + extra_boost
        + rng.normal(0, 7, rows)
        - 18.0
    )
    final_grade = np.clip(grade, 5, 99).round(1)
    passed = (final_grade >= 50).astype(int)

    return pd.DataFrame({
        "study_hours_per_week": study_hours,
        "attendance_pct": attendance,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "assignments_completed": assignments,
        "parental_education": parental_education,
        "extracurricular": extracurricular,
        "final_grade": final_grade,
        "passed": passed,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Generate the sample student dataset.")
    parser.add_argument("--rows", type=int, default=500,
                        help="Number of rows to generate (default: 500).")
    parser.add_argument("--output", default="data/student_performance.csv",
                        help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for reproducibility (default: 42).")
    args = parser.parse_args()

    df = generate(rows=args.rows, seed=args.seed)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")
    print(f"Pass rate: {df['passed'].mean():.1%}")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
