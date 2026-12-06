"""Rule-based + statistical insight generation (Day 5)."""
from __future__ import annotations

import pandas as pd

import config
from src import metrics


def generate_insights(df: pd.DataFrame) -> list[str]:
    out: list[str] = []
    perf, eng = df["performance"].mean(), df["engagement"].mean()

    # 1. overall performance
    if perf > config.PERF_EXCELLENT:
        out.append(f"📈 Overall performance is excellent ({perf:.1f}%). Students are doing very well.")
    elif perf > config.PERF_GOOD:
        out.append(f"📊 Overall performance is good ({perf:.1f}%), with room to improve in some areas.")
    else:
        out.append(f"⚠️ Overall performance is low ({perf:.1f}%). Review teaching methods and materials.")

    # 2. engagement
    if eng > config.ENG_HIGH:
        out.append(f"🔥 Engagement is high ({eng:.1f}%). Learning material is holding attention.")
    elif eng > config.ENG_MODERATE:
        out.append(f"💡 Engagement is moderate ({eng:.1f}%). Add interactive elements to lift participation.")
    else:
        out.append(f"📢 Engagement is low ({eng:.1f}%). Review course content and delivery.")

    # 3. subjects
    ss = metrics.subject_stats(df)
    best, worst = ss["avg_performance"].idxmax(), ss["avg_performance"].idxmin()
    out.append(f"🎯 Best performing subject: {best} ({ss.loc[best, 'avg_performance']:.1f}%)")
    out.append(f"📚 Subject needing most support: {worst} ({ss.loc[worst, 'avg_performance']:.1f}%)")
    spread = ss["avg_performance"].max() - ss["avg_performance"].min()
    if spread > 8:
        out.append(f"↔️ A {spread:.1f}-point gap separates the strongest and weakest subjects - "
                   f"consider extra {worst} practice.")

    # 4. correlation
    corr = df["engagement"].corr(df["performance"])
    if corr > config.CORR_STRONG:
        out.append(f"🔗 Strong positive engagement-performance correlation (r={corr:.2f}): "
                   "raising engagement is likely to raise scores.")
    elif corr > config.CORR_MODERATE:
        out.append(f"📈 Moderate engagement-performance correlation (r={corr:.2f}).")
    else:
        out.append(f"🤔 Weak engagement-performance correlation (r={corr:.2f}); other factors matter.")

    # 5. trend over time
    d = metrics.daily_trends(df)
    slope = metrics.linear_trend(d.index, d["performance"])
    if slope > 0.1:
        out.append(f"🚀 Cohort performance is rising ({slope:+.2f} points/day).")
    elif slope < -0.1:
        out.append(f"📉 Cohort performance is falling ({slope:+.2f} points/day) - investigate.")
    else:
        out.append(f"➖ Cohort performance is flat ({slope:+.2f} points/day).")

    # 6. weekday effect
    wd = metrics.weekday_pattern(df)["engagement"]
    out.append(f"📅 Engagement peaks on {wd.idxmax()} ({wd.max():.1f}%) and dips on "
               f"{wd.idxmin()} ({wd.min():.1f}%).")

    # 7. students
    s = metrics.all_student_summaries(df)
    n_risk = int((s["status"] == "At Risk").sum())
    n_top = int((s["status"] == "Excelling").sum())
    out.append(f"🚨 {n_risk} of {len(s)} students are At Risk: " +
               (", ".join(s.index[s["status"] == "At Risk"][:8]) or "none") +
               (" ..." if n_risk > 8 else ""))
    out.append(f"🏆 {n_top} students are Excelling (high performance and engagement).")
    most_improved = s["trend_per_day"].idxmax()
    out.append(f"⭐ Most improved: {most_improved} ({s.loc[most_improved, 'trend_per_day']:+.2f} points/day).")

    # 8. study time
    tcorr = df["time_spent"].corr(df["performance"])
    out.append(f"⏱️ Study time vs performance correlation is r={tcorr:.2f}: "
               + ("more time tends to mean better scores." if tcorr > 0.3
                  else "time alone is not a strong predictor - focus on quality of study."))
    return out


def recommendations(df: pd.DataFrame) -> list[str]:
    s = metrics.all_student_summaries(df)
    ss = metrics.subject_stats(df)
    recs = [f"Add targeted practice for {ss['avg_performance'].idxmin()}, the lowest-scoring subject.",
            "Schedule check-ins for At Risk students and pair them with Excelling peers."]
    if df["engagement"].mean() <= config.ENG_HIGH:
        recs.append("Increase interactive content (quizzes, projects, live sessions) to lift engagement.")
    wd = metrics.weekday_pattern(df)["engagement"]
    recs.append(f"Plan lighter, more engaging activities on {wd.idxmin()}, when engagement is lowest.")
    if (s["trend_per_day"] < 0).any():
        recs.append(f"{int((s['trend_per_day'] < 0).sum())} students show declining scores - send personalised feedback.")
    recs.append("Monitor the dashboard weekly and encourage consistent daily study habits.")
    return recs
