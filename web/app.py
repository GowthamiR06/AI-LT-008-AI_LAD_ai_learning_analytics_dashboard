"""Interactive web dashboard (bonus: Flask dashboard, real-time updates, export).

Run:  python web/app.py   ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
from flask import Flask, Response, abort, jsonify, render_template, request

import config
from src import (data_generator, data_loader, insights, metrics, predictive,
                 reports, visualizations as viz)

app = Flask(__name__)


class DataStore:
    """Thread-safe in-memory store; loads the CSV if present, else generates data."""

    def __init__(self):
        self.lock = threading.Lock()
        self.df = (data_loader.load_csv() if config.DEFAULT_CSV.exists()
                   else data_generator.generate_learning_data())
        self.version = 0

    def snapshot(self):
        with self.lock:
            return self.df.copy(), self.version

    def add_day(self):
        with self.lock:
            self.df = data_generator.simulate_next_day(self.df)
            self.version += 1


store = DataStore()


def _filtered(subject: str | None):
    df, _ = store.snapshot()
    if subject and subject != "All":
        df = df[df["subject"] == subject]
    return df


CHARTS = {
    "overview": lambda df, sid: viz.create_overview_dashboard(df),
    "trend": lambda df, sid: viz.create_engagement_trend(df),
    "subjects": lambda df, sid: viz.create_subject_analytics(df),
    "engagement": lambda df, sid: viz.create_engagement_analysis(df),
    "forecast": lambda df, sid: viz.create_forecast_chart(df),
    "leaderboard": lambda df, sid: viz.create_leaderboard(df),
    "student": lambda df, sid: viz.create_progress_chart(df, sid),
}


@app.route("/")
def index():
    subject = request.args.get("subject", "All")
    df = _filtered(subject)
    full, version = store.snapshot()
    summ = metrics.all_student_summaries(df)
    return render_template(
        "index.html", kpis=metrics.overall_kpis(df), insights=insights.generate_insights(df),
        recs=insights.recommendations(df), subjects=["All"] + config.SUBJECTS, subject=subject,
        students=list(full["student_id"].unique()), version=version,
        table=summ.head(10).reset_index().to_dict("records"),
        risk=summ[summ["status"] == "At Risk"].reset_index().to_dict("records"))


@app.route("/student/<sid>")
def student(sid):
    df, version = store.snapshot()
    summary = metrics.create_student_summary(df, sid)
    if summary is None:
        abort(404, f"Student {sid} not found")
    fc = predictive.forecast_students(df).loc[sid]
    return render_template("student.html", s=summary, fc=fc, sid=sid, version=version,
                           students=list(df["student_id"].unique()))


@app.route("/chart/<name>.png")
def chart(name):
    if name not in CHARTS:
        abort(404)
    df = _filtered(request.args.get("subject"))
    fig = CHARTS[name](df, request.args.get("student"))
    if fig is None:
        abort(404)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    return Response(buf.getvalue(), mimetype="image/png", headers={"Cache-Control": "no-store"})


@app.route("/api/summary")
def api_summary():
    df, version = store.snapshot()
    return jsonify(version=version, kpis=metrics.overall_kpis(df),
                   insights=insights.generate_insights(df))


@app.route("/api/student/<sid>")
def api_student(sid):
    df, _ = store.snapshot()
    s = metrics.create_student_summary(df, sid)
    return (jsonify(s) if s else (jsonify(error="not found"), 404))


@app.route("/api/simulate-day", methods=["POST"])
def api_simulate():
    store.add_day()
    return api_summary()


@app.route("/export/report.html")
def export_html():
    df, _ = store.snapshot()
    paths = {}
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        paths = viz.save_all(df, tmp)
        html = reports.build_html_report(df, paths)
    return Response(html, mimetype="text/html",
                    headers={"Content-Disposition": "attachment; filename=analytics_report.html"})


@app.route("/export/<name>.csv")
def export_csv(name):
    df, _ = store.snapshot()
    tables = {"students": metrics.all_student_summaries(df), "subjects": metrics.subject_stats(df),
              "raw": df.set_index("student_id")}
    if name not in tables:
        abort(404)
    return Response(tables[name].to_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}.csv"})


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
