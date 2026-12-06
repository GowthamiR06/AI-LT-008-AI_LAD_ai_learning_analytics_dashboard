"""Synthetic learning-data generation (Day 2 of the timeline).

Each row = one student on one day: which subject they studied, how engaged they
were, how well they performed and how long they studied.  The generator bakes in
realistic structure so the analytics have something real to find:

* every student has their own ability, motivation and learning rate
* performance is partly driven by engagement (so correlations are meaningful)
* harder subjects score lower, weekends have lower engagement
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def generate_learning_data(n_students: int = config.N_STUDENTS,
                           n_days: int = config.N_DAYS,
                           seed: int = config.RANDOM_SEED,
                           end_date=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
    start = end - pd.Timedelta(days=n_days - 1)
    subjects = config.SUBJECTS

    rows = []
    for i in range(n_students):
        sid = f"S{i + 1:03d}"
        ability = float(np.clip(rng.normal(65, 11), 35, 90))
        motivation = float(rng.uniform(40, 95))
        learn_rate = float(rng.normal(0.15, 0.20))        # points gained per day

        for d in range(n_days):
            date = start + pd.Timedelta(days=d)
            subject = str(rng.choice(subjects))
            weekend_penalty = -8 if date.dayofweek >= 5 else 0

            engagement = np.clip(motivation + weekend_penalty + rng.normal(0, 6), 0, 100)
            performance = np.clip(
                ability + learn_rate * d
                + config.SUBJECT_DIFFICULTY[subject]
                + 0.4 * (engagement - 60)
                + rng.normal(0, 4), 0, 100)
            time_spent = int(np.clip(15 + 0.7 * engagement + rng.normal(0, 12), 15, 120))
            quizzes = int(rng.poisson(max(0.5, engagement / 30)))

            rows.append({
                "student_id": sid, "day": d + 1, "date": date, "subject": subject,
                "engagement": round(float(engagement), 1),
                "performance": round(float(performance), 1),
                "time_spent": time_spent, "quizzes_completed": quizzes,
            })
    return pd.DataFrame(rows)


def simulate_next_day(df: pd.DataFrame, seed: int | None = None) -> pd.DataFrame:
    """Append one new day of activity for every student (real-time update demo).

    Each student's new record is based on their own last-7-day behaviour plus noise.
    """
    rng = np.random.default_rng(seed)
    last_day = int(df["day"].max())
    next_date = df["date"].max() + pd.Timedelta(days=1)
    recent = df[df["day"] > last_day - 7]
    base = recent.groupby("student_id")[["engagement", "performance"]].mean()

    new_rows = []
    for sid, r in base.iterrows():
        subject = str(rng.choice(config.SUBJECTS))
        weekend = -8 if next_date.dayofweek >= 5 else 0
        eng = float(np.clip(r["engagement"] + weekend + rng.normal(0, 5), 0, 100))
        perf = float(np.clip(r["performance"] + rng.normal(0, 3.5), 0, 100))
        new_rows.append({
            "student_id": sid, "day": last_day + 1, "date": next_date, "subject": subject,
            "engagement": round(eng, 1), "performance": round(perf, 1),
            "time_spent": int(np.clip(15 + 0.7 * eng + rng.normal(0, 12), 15, 120)),
            "quizzes_completed": int(rng.poisson(max(0.5, eng / 30))),
        })
    return pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
