"""Report generation & export (bonus: Export Reports)."""
from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import insights as ins
from src import metrics, predictive


def generate_report(df: pd.DataFrame) -> str:
    """Plain-text/Markdown comprehensive report (same sections as the task sample)."""
    k = metrics.overall_kpis(df)
    ss = metrics.subject_stats(df)
    lines = [
        "# 📊 AI Learning Analytics Report", "=" * 50,
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}", "",
        "## 📋 Overview",
        f"- Total Students: {k['students']}", f"- Total Days: {k['days']}",
        f"- Total Subjects: {k['subjects']}", f"- Total Records: {k['records']}", "",
        "## 📈 Key Metrics",
        f"- Average Performance: {k['avg_performance']}%",
        f"- Average Engagement: {k['avg_engagement']}%",
        f"- Average Study Time: {k['avg_time_spent']} min/day",
        f"- Total Study Hours: {k['total_study_hours']}",
        f"- Best Performing Subject: {ss['avg_performance'].idxmax()}",
        f"- Worst Performing Subject: {ss['avg_performance'].idxmin()}", "",
        "## 💡 Insights", *[f"- {i}" for i in ins.generate_insights(df)], "",
        "## 📊 Subject Performance Summary",
    ]
    for subj, r in ss.iterrows():
        lines.append(f"- {subj}: Performance {r.avg_performance}%, "
                     f"Engagement {r.avg_engagement}%, Time {r.avg_time_spent} min")
    f = predictive.forecast_cohort(df)
    lines += ["", "## 🔮 7-Day Forecast",
              f"- Cohort performance expected to reach {f['predicted'].iloc[-1]:.1f}% "
              f"(range {f['lower'].iloc[-1]:.1f}-{f['upper'].iloc[-1]:.1f}%) by day {f.index[-1]}"]
    lines += ["", "## 🎯 Recommendations",
              *[f"{i}. {r}" for i, r in enumerate(ins.recommendations(df), 1)]]
    return "\n".join(lines)


def student_report(df: pd.DataFrame, student_id: str) -> str:
    s = metrics.create_student_summary(df, student_id)
    if s is None:
        return f"Student {student_id} not found"
    return "\n".join([
        f"👤 Student {student_id} - {s['status']}", "-" * 40,
        f"Rank: {s['rank']} of {s['total_students']} (top {100 - s['percentile'] + 1}%)",
        f"Avg Performance: {s['avg_performance']}%", f"Avg Engagement: {s['avg_engagement']}%",
        f"Total Study Time: {s['total_time']} min", f"Best Subject: {s['best_subject']}",
        f"Weakest Subject: {s['weakest_subject']}", f"Trend: {s['trend_per_day']:+.2f} points/day",
        f"Days Active: {s['days_active']}", f"Subjects Covered: {s['subjects_completed']}"])


def export_csvs(df: pd.DataFrame, out_dir: Path | str) -> dict[str, Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    files = {
        "student_summaries": metrics.all_student_summaries(df),
        "subject_stats": metrics.subject_stats(df),
        "daily_trends": metrics.daily_trends(df),
        "student_forecast": predictive.forecast_students(df),
    }
    paths = {}
    for name, t in files.items():
        paths[name] = out / f"{name}.csv"
        t.to_csv(paths[name])
    return paths


def _b64(fig_or_path) -> str:
    if isinstance(fig_or_path, (str, Path)):
        return base64.b64encode(Path(fig_or_path).read_bytes()).decode()
    buf = io.BytesIO()
    fig_or_path.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def build_html_report(df: pd.DataFrame, chart_paths: dict[str, Path]) -> str:
    k = metrics.overall_kpis(df)
    ss = metrics.subject_stats(df)
    s = metrics.all_student_summaries(df)
    risk = s[s["status"] == "At Risk"][["avg_performance", "avg_engagement", "trend_per_day", "weakest_subject"]]
    imgs = "".join(
        f'<h2>{n.replace("_", " ").title()}</h2><img src="data:image/png;base64,{_b64(p)}" style="max-width:100%">'
        for n, p in chart_paths.items())
    tiles = "".join(f'<div class="k"><b>{v}</b><span>{l}</span></div>' for l, v in [
        ("Students", k["students"]), ("Avg Performance", f"{k['avg_performance']}%"),
        ("Avg Engagement", f"{k['avg_engagement']}%"), ("Study Hours", f"{k['total_study_hours']:.0f}")])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Learning Analytics Report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:auto;padding:24px;color:#222}}
.k{{display:inline-block;background:#10B981;color:#fff;border-radius:8px;padding:14px 22px;margin:4px;text-align:center}}
.k b{{display:block;font-size:26px}} table{{border-collapse:collapse;margin:10px 0}}
td,th{{border:1px solid #ccc;padding:5px 10px;text-align:right}} th{{background:#f0f0f0}}</style></head><body>
<h1>📊 AI Learning Analytics Report</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M}</p>{tiles}
<h2>💡 Insights</h2><ul>{''.join(f'<li>{i}</li>' for i in ins.generate_insights(df))}</ul>
<h2>🎯 Recommendations</h2><ol>{''.join(f'<li>{r}</li>' for r in ins.recommendations(df))}</ol>
<h2>Subject Statistics</h2>{ss.to_html()}
<h2>At-Risk Students ({len(risk)})</h2>{risk.to_html()}{imgs}</body></html>"""


def write_all(df: pd.DataFrame, out_dir: Path | str, chart_paths: dict[str, Path]) -> dict[str, Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    paths = {"report_md": out / "analytics_report.md", "report_html": out / "analytics_report.html"}
    paths["report_md"].write_text(generate_report(df), encoding="utf-8")
    paths["report_html"].write_text(build_html_report(df, chart_paths), encoding="utf-8")
    paths.update(export_csvs(df, out))
    return paths
