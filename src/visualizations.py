"""All charts (Day 3).  Uses matplotlib's object-oriented Figure API (not pyplot)
so figures are thread-safe and can be served by the Flask dashboard."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src import metrics, predictive

sns.set_theme(style="darkgrid", palette="husl")
C_ENG, C_PERF, C_TIME = "#3B82F6", "#10B981", "#EF4444"
STATUS_COLORS = {"Excelling": "#10B981", "On Track": "#3B82F6", "At Risk": "#EF4444"}


def _fig(w, h) -> Figure:
    return Figure(figsize=(w, h))


def _title(ax, text, size=12):
    ax.set_title(text, fontsize=size, fontweight="bold")


# ---------------------------------------------------------------- student
def create_progress_chart(df, student_id):
    sd = df[df["student_id"] == student_id]
    if sd.empty:
        return None
    fig = _fig(12, 10)
    ax1, ax2 = fig.subplots(2, 1)

    daily = sd.groupby("day")[["engagement", "performance"]].mean()
    cohort = df.groupby("day")["performance"].mean()
    ax1.plot(daily.index, daily["engagement"], color=C_ENG, lw=2, label="Engagement")
    ax1.plot(daily.index, daily["performance"], color=C_PERF, lw=2, label="Performance")
    ax1.plot(cohort.index, cohort.values, "--", color="gray", lw=1.5, label="Cohort avg performance")
    slope = metrics.linear_trend(daily.index, daily["performance"])
    z = np.polyfit(daily.index, daily["performance"], 1)
    ax1.plot(daily.index, np.polyval(z, daily.index), ":", color="black", lw=1.5,
             label=f"Trend ({slope:+.2f}/day)")
    _title(ax1, f"Daily Progress - Student {student_id}", 14)
    ax1.set(xlabel="Day", ylabel="Score (%)")
    ax1.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=4, frameon=False)

    sp = metrics.student_subject_performance(df, student_id)
    colors = [plt_viridis(v) for v in np.linspace(0, 1, len(sp))]
    ax2.barh(sp.index, sp.values, color=colors)
    for i, v in enumerate(sp.values):
        ax2.text(v + 1, i, f"{v:.1f}%", va="center")
    ax2.set_xlim(0, 105)
    _title(ax2, "Subject-wise Performance", 14)
    ax2.set_xlabel("Average Performance (%)")
    fig.tight_layout()
    return fig


def plt_viridis(v):
    from matplotlib import colormaps
    return colormaps["viridis"](v)


# ---------------------------------------------------------------- subjects
def create_subject_analytics(df):
    ss = metrics.subject_stats(df)
    fig = _fig(14, 10)
    axes = fig.subplots(2, 2)

    for ax, col, color, title, yl in [
        (axes[0, 0], "avg_performance", "#8B5CF6", "Average Performance by Subject", "Score (%)"),
        (axes[0, 1], "avg_engagement", "#10B981", "Average Engagement by Subject", "Engagement (%)"),
        (axes[1, 0], "avg_time_spent", "#F59E0B", "Average Time Spent by Subject", "Minutes"),
    ]:
        s = ss[col].sort_values()
        ax.bar(s.index, s.values, color=color)
        for i, v in enumerate(s.values):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        _title(ax, title)
        ax.set_ylabel(yl)
        ax.tick_params(axis="x", rotation=45)

    sns.heatmap(metrics.correlation_matrix(df), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=axes[1, 1])
    _title(axes[1, 1], "Correlation Matrix")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- trends
def create_engagement_trend(df):
    d = metrics.daily_trends(df)
    fig = _fig(14, 6)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(d.index, d["engagement"], color=C_ENG, lw=1, alpha=.5)
    ax1.plot(d.index, d["engagement_roll"], color=C_ENG, lw=2.5, label="Engagement (7-day avg)")
    ax1.plot(d.index, d["performance"], color=C_PERF, lw=1, alpha=.5)
    ax1.plot(d.index, d["performance_roll"], color=C_PERF, lw=2.5, label="Performance (7-day avg)")
    ax1.fill_between(d.index, d["engagement"], alpha=.12, color=C_ENG)
    _title(ax1, "Learning Trends Over Time")
    ax1.set(xlabel="Day", ylabel="Score (%)")
    ax1.legend()

    ax2.plot(d.index, d["time_spent"], color=C_TIME, lw=1, alpha=.5)
    ax2.plot(d.index, d["time_spent_roll"], color=C_TIME, lw=2.5, label="7-day avg")
    ax2.fill_between(d.index, d["time_spent"], alpha=.15, color=C_TIME)
    _title(ax2, "Daily Study Time Trend")
    ax2.set(xlabel="Day", ylabel="Minutes")
    ax2.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- engagement analysis
def create_engagement_analysis(df):
    fig = _fig(14, 10)
    ax1, ax2, ax3, ax4 = fig.subplots(2, 2).ravel()
    s = metrics.all_student_summaries(df)

    sns.regplot(data=df, x="engagement", y="performance", ax=ax1,
                scatter_kws={"alpha": .25, "s": 14}, line_kws={"color": "red"})
    r = df["engagement"].corr(df["performance"])
    _title(ax1, f"Engagement vs Performance (r = {r:.2f})")

    sns.histplot(df["engagement"], bins=25, kde=True, color=C_ENG, ax=ax2)
    _title(ax2, "Engagement Distribution")

    wd = metrics.weekday_pattern(df)
    sns.heatmap(wd.T, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax3, cbar=False)
    _title(ax3, "Weekday Pattern (mean values)")
    ax3.tick_params(axis="x", rotation=45)

    for status, c in STATUS_COLORS.items():
        m = s["status"] == status
        ax4.scatter(s.loc[m, "avg_engagement"], s.loc[m, "avg_performance"], s=70, c=c,
                    label=f"{status} ({int(m.sum())})", edgecolor="white")
    _title(ax4, "Student Segments")
    ax4.set(xlabel="Avg Engagement (%)", ylabel="Avg Performance (%)")
    ax4.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- prediction
def create_forecast_chart(df, horizon=7):
    d = metrics.daily_trends(df)
    f = predictive.forecast_cohort(df, horizon)
    fig = _fig(11, 5.5)
    ax = fig.subplots()
    ax.plot(d.index, d["performance"], color=C_PERF, lw=2, label="Actual avg performance")
    ax.plot(f.index, f["predicted"], "--", color="#8B5CF6", lw=2, label=f"Forecast (next {horizon} days)")
    ax.fill_between(f.index, f["lower"], f["upper"], color="#8B5CF6", alpha=.18, label="95% band")
    _title(ax, "Cohort Performance Forecast", 14)
    ax.set(xlabel="Day", ylabel="Performance (%)")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- leaderboard
def create_leaderboard(df, n=8):
    s = metrics.all_student_summaries(df)
    top, bottom = s.head(n), s.tail(n).iloc[::-1]
    fig = _fig(12, 5.5)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.barh(top.index[::-1], top["avg_performance"][::-1], color=C_PERF)
    _title(ax1, f"Top {n} Students")
    ax2.barh(bottom.index[::-1], bottom["avg_performance"][::-1], color=C_TIME)
    _title(ax2, f"Bottom {n} Students")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 100)
        ax.set_xlabel("Avg Performance (%)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- overview dashboard
def create_overview_dashboard(df):
    k = metrics.overall_kpis(df)
    s = metrics.all_student_summaries(df)
    ss = metrics.subject_stats(df)
    d = metrics.daily_trends(df)

    fig = _fig(16, 13)
    gs = fig.add_gridspec(4, 4, height_ratios=[.55, 1.2, 1.2, 1.2], hspace=.5, wspace=.35)
    fig.suptitle("AI Learning Analytics Dashboard", fontsize=20, fontweight="bold")

    tiles = [("Students", k["students"], "#6366F1"), ("Avg Performance", f"{k['avg_performance']}%", C_PERF),
             ("Avg Engagement", f"{k['avg_engagement']}%", C_ENG),
             ("Study Hours", f"{k['total_study_hours']:,.0f}", "#F59E0B")]
    for i, (label, val, color) in enumerate(tiles):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(color)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(.5, .6, str(val), ha="center", va="center", fontsize=24, fontweight="bold", color="white")
        ax.text(.5, .18, label, ha="center", va="center", fontsize=11, color="white")

    ax = fig.add_subplot(gs[1, :3])
    ax.plot(d.index, d["engagement_roll"], color=C_ENG, lw=2.5, label="Engagement")
    ax.plot(d.index, d["performance_roll"], color=C_PERF, lw=2.5, label="Performance")
    _title(ax, "Cohort Trends (7-day rolling avg)")
    ax.set(xlabel="Day", ylabel="%")
    ax.legend()

    ax = fig.add_subplot(gs[1, 3])
    counts = s["status"].value_counts().reindex(list(STATUS_COLORS)).fillna(0)
    ax.pie(counts.values, labels=[f"{i}\n({int(v)})" for i, v in counts.items()],
           colors=list(STATUS_COLORS.values()), startangle=90, wedgeprops={"edgecolor": "white"})
    _title(ax, "Student Status")

    ax = fig.add_subplot(gs[2, :2])
    srt = ss["avg_performance"].sort_values()
    ax.barh(srt.index, srt.values, color="#8B5CF6")
    for i, v in enumerate(srt.values):
        ax.text(v + .5, i, f"{v:.1f}", va="center", fontsize=9)
    _title(ax, "Subject-wise Performance")
    ax.set_xlim(0, 100)

    ax = fig.add_subplot(gs[2, 2:])
    sns.scatterplot(data=df.sample(min(len(df), 600), random_state=1), x="engagement",
                    y="performance", hue="subject", s=25, alpha=.7, ax=ax, legend=False)
    _title(ax, f"Engagement vs Performance (r={df['engagement'].corr(df['performance']):.2f})")

    ax = fig.add_subplot(gs[3, :2])
    sns.heatmap(metrics.weekday_pattern(df).T, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=ax)
    _title(ax, "Weekday Activity Pattern")
    ax.tick_params(axis="x", rotation=30)

    ax = fig.add_subplot(gs[3, 2:])
    top = s.head(5); bot = s.tail(5)
    both = pd.concat([top, bot])
    ax.barh(both.index[::-1], both["avg_performance"][::-1],
            color=[C_TIME] * 5 + [C_PERF] * 5)
    _title(ax, "Top 5 / Bottom 5 Students")
    ax.set_xlim(0, 100)
    return fig


# ---------------------------------------------------------------- save helpers
def save_all(df, out_dir, student_id=None, dpi=110) -> dict[str, Path]:
    """Render every dashboard chart to PNG files and return {name: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    student_id = student_id or metrics.all_student_summaries(df).index[0]
    charts = {
        "overview_dashboard": create_overview_dashboard(df),
        "student_progress": create_progress_chart(df, student_id),
        "subject_analytics": create_subject_analytics(df),
        "engagement_trend": create_engagement_trend(df),
        "engagement_analysis": create_engagement_analysis(df),
        "forecast": create_forecast_chart(df),
        "leaderboard": create_leaderboard(df),
    }
    paths = {}
    for name, fig in charts.items():
        p = out / f"{name}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths[name] = p
    return paths
