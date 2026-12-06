"""Learning metrics & analytics (Day 4).  Pure pandas/numpy - no plotting here."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


# ------------------------------------------------------------------ overall
def overall_kpis(df: pd.DataFrame) -> dict:
    return {
        "students": int(df["student_id"].nunique()),
        "days": int(df["day"].nunique()),
        "subjects": int(df["subject"].nunique()),
        "records": int(len(df)),
        "avg_performance": round(float(df["performance"].mean()), 1),
        "avg_engagement": round(float(df["engagement"].mean()), 1),
        "avg_time_spent": round(float(df["time_spent"].mean()), 1),
        "total_study_hours": round(float(df["time_spent"].sum() / 60), 1),
    }


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["engagement", "performance", "time_spent", "quizzes_completed"] if c in df]
    return df[cols].corr()


# ------------------------------------------------------------------ subjects
def subject_stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("subject")
    out = pd.DataFrame({
        "avg_performance": g["performance"].mean(),
        "std_performance": g["performance"].std(),
        "avg_engagement": g["engagement"].mean(),
        "avg_time_spent": g["time_spent"].mean(),
        "sessions": g.size(),
    }).round(1)
    return out.sort_values("avg_performance", ascending=False)


# ------------------------------------------------------------------ time
def daily_trends(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    d = df.groupby("day").agg(date=("date", "first"),
                              performance=("performance", "mean"),
                              engagement=("engagement", "mean"),
                              time_spent=("time_spent", "mean"))
    for c in ["performance", "engagement", "time_spent"]:
        d[f"{c}_roll"] = d[c].rolling(window, min_periods=1).mean()
    return d


def weekly_progress(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["week"] = (d["day"] - 1) // 7 + 1
    return d.groupby("week")[["performance", "engagement", "time_spent"]].mean().round(1)


def weekday_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """Mean engagement by weekday (rows) x metric (cols)."""
    d = df.copy()
    d["weekday"] = d["date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    t = d.groupby("weekday")[["engagement", "performance", "time_spent"]].mean()
    return t.reindex([o for o in order if o in t.index])


def linear_trend(x, y) -> float:
    """Slope of a straight-line fit (units of y per unit of x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


# ------------------------------------------------------------------ students
def all_student_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """One row per student with core metrics, trend and status."""
    g = df.groupby("student_id")
    s = pd.DataFrame({
        "avg_performance": g["performance"].mean(),
        "avg_engagement": g["engagement"].mean(),
        "total_time": g["time_spent"].sum(),
        "consistency": g["performance"].std(),            # lower = steadier
        "days_active": g["day"].nunique(),
        "subjects_completed": g["subject"].nunique(),
    })
    s["trend_per_day"] = pd.Series({sid: linear_trend(x["day"], x["performance"]) for sid, x in g})

    by_subj = df.groupby(["student_id", "subject"])["performance"].mean().unstack()
    s["best_subject"] = by_subj.idxmax(axis=1)
    s["weakest_subject"] = by_subj.idxmin(axis=1)

    s["status"] = s.apply(_classify, axis=1)
    s["rank"] = s["avg_performance"].rank(ascending=False, method="min").astype(int)
    s["percentile"] = (s["avg_performance"].rank(pct=True) * 100).round(0).astype(int)
    return s.round(2).sort_values("rank")


def _classify(r) -> str:
    if r["avg_performance"] < config.AT_RISK_PERFORMANCE or \
            (r["trend_per_day"] < config.AT_RISK_DECLINE and r["avg_performance"] < 70):
        return "At Risk"
    if r["avg_performance"] >= config.EXCELLING_PERFORMANCE and \
            r["avg_engagement"] >= config.EXCELLING_ENGAGEMENT:
        return "Excelling"
    return "On Track"


def create_student_summary(df: pd.DataFrame, student_id: str) -> dict | None:
    """Per-student report card (same keys as the task's sample + extras)."""
    sd = df[df["student_id"] == student_id]
    if sd.empty:
        return None
    row = all_student_summaries(df).loc[student_id]
    return {
        "student_id": student_id,
        "avg_performance": round(float(sd["performance"].mean()), 1),
        "avg_engagement": round(float(sd["engagement"].mean()), 1),
        "total_time": int(sd["time_spent"].sum()),
        "best_subject": row["best_subject"],
        "weakest_subject": row["weakest_subject"],
        "subjects_completed": int(sd["subject"].nunique()),
        "days_active": int(sd["day"].nunique()),
        "trend_per_day": round(float(row["trend_per_day"]), 2),
        "status": row["status"],
        "rank": int(row["rank"]),
        "percentile": int(row["percentile"]),
        "total_students": int(df["student_id"].nunique()),
    }


def student_subject_performance(df: pd.DataFrame, student_id: str) -> pd.Series:
    return (df[df["student_id"] == student_id]
            .groupby("subject")["performance"].mean().sort_values())
