"""Predictive analytics (bonus feature).

1. forecast_cohort   - linear forecast of next N days of cohort performance
2. forecast_students - per-student projected score & trend label
3. train_performance_model - RandomForest predicting performance from behaviour
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import linear_trend


def forecast_cohort(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """Straight-line forecast of mean daily performance with a ~95% band."""
    daily = df.groupby("day")["performance"].mean()
    x, y = daily.index.values.astype(float), daily.values
    slope, intercept = np.polyfit(x, y, 1)
    resid_sd = float(np.std(y - (slope * x + intercept), ddof=2)) if len(x) > 2 else 0.0
    future = np.arange(x.max() + 1, x.max() + horizon + 1)
    pred = slope * future + intercept
    return pd.DataFrame({"day": future.astype(int),
                         "predicted": np.clip(pred, 0, 100),
                         "lower": np.clip(pred - 1.96 * resid_sd, 0, 100),
                         "upper": np.clip(pred + 1.96 * resid_sd, 0, 100)}).set_index("day")


def forecast_students(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    rows = []
    last_day = df["day"].max()
    for sid, g in df.groupby("student_id"):
        slope = linear_trend(g["day"], g["performance"])
        intercept = g["performance"].mean() - slope * g["day"].mean()
        pred = float(np.clip(slope * (last_day + horizon) + intercept, 0, 100))
        rows.append({"student_id": sid,
                     "current_avg": round(g.sort_values("day")["performance"].tail(7).mean(), 1),
                     "predicted": round(pred, 1),
                     "trend_per_day": round(slope, 3),
                     "outlook": "Improving" if slope > 0.15 else "Declining" if slope < -0.15 else "Stable"})
    out = pd.DataFrame(rows).set_index("student_id")
    out["change"] = (out["predicted"] - out["current_avg"]).round(1)
    return out.sort_values("change")


def train_performance_model(df: pd.DataFrame, seed: int = 42) -> dict | None:
    """Predict a session's performance from engagement, time, subject, day.

    Returns metrics + feature importances, or None if scikit-learn is missing.
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.model_selection import train_test_split
    except ImportError:                                         # pragma: no cover
        return None

    feats = ["engagement", "time_spent", "day"]
    if "quizzes_completed" in df:
        feats.append("quizzes_completed")
    X = pd.get_dummies(df[feats + ["subject"]], columns=["subject"], dtype=float)
    y = df["performance"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=seed, n_jobs=-1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return {"model": model, "columns": list(X.columns),
            "r2": round(float(r2_score(yte, pred)), 3),
            "mae": round(float(mean_absolute_error(yte, pred)), 2),
            "importances": imp.round(3)}
