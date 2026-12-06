"""Loading, saving and validating learning data (CSV based - no database needed)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config


def save_csv(df: pd.DataFrame, path: Path | str = config.DEFAULT_CSV) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_csv(path: Path | str = config.DEFAULT_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df


def validate_data(df: pd.DataFrame) -> dict:
    """Return a data-quality report (Day 2: 'Validate data quality')."""
    pct_cols = ["engagement", "performance"]
    report = {
        "rows": len(df),
        "students": df["student_id"].nunique(),
        "days": df["day"].nunique(),
        "subjects": df["subject"].nunique(),
        "missing_values": int(df[config.REQUIRED_COLUMNS].isna().sum().sum()),
        "duplicate_student_days": int(df.duplicated(["student_id", "day"]).sum()),
        "out_of_range_pct": int(((df[pct_cols] < 0) | (df[pct_cols] > 100)).sum().sum()),
        "non_positive_time": int((df["time_spent"] <= 0).sum()),
    }
    report["is_valid"] = (report["missing_values"] == 0
                          and report["duplicate_student_days"] == 0
                          and report["out_of_range_pct"] == 0
                          and report["non_positive_time"] == 0)
    return report


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates / missing rows and clip percentages into 0-100."""
    df = df.dropna(subset=config.REQUIRED_COLUMNS).drop_duplicates(["student_id", "day"]).copy()
    df[["engagement", "performance"]] = df[["engagement", "performance"]].clip(0, 100)
    return df.reset_index(drop=True)
