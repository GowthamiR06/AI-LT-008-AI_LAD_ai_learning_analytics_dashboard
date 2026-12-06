"""Run with:  python -m unittest discover -s tests -v   (or pytest)"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
import pandas as pd
matplotlib.use("Agg")

import config
from src import (data_generator as dg, data_loader as dl, insights, metrics,
                 predictive, reports, visualizations as viz)


class TestAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = dg.generate_learning_data(50, 30, seed=1)

    def test_shape_and_ranges(self):
        self.assertEqual(len(self.df), 1500)
        self.assertEqual(self.df["student_id"].nunique(), 50)
        self.assertTrue(self.df[["engagement", "performance"]].stack().between(0, 100).all())
        self.assertTrue(dl.validate_data(self.df)["is_valid"])

    def test_reproducible(self):
        a = dg.generate_learning_data(5, 5, seed=3, end_date="2026-01-01")
        b = dg.generate_learning_data(5, 5, seed=3, end_date="2026-01-01")
        self.assertTrue(a.equals(b))

    def test_clean_data_fixes_problems(self):
        bad = self.df.copy()
        bad.loc[0, "performance"] = 150
        bad = pd.concat([bad, bad.iloc[[1]]], ignore_index=True)
        self.assertFalse(dl.validate_data(bad)["is_valid"])
        self.assertTrue(dl.validate_data(dl.clean_data(bad))["is_valid"])

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            p = dl.save_csv(self.df, Path(t) / "x.csv")
            self.assertEqual(len(dl.load_csv(p)), len(self.df))

    def test_kpis_match_pandas(self):
        k = metrics.overall_kpis(self.df)
        self.assertAlmostEqual(k["avg_performance"], round(self.df["performance"].mean(), 1))

    def test_student_summary(self):
        s = metrics.create_student_summary(self.df, "S001")
        self.assertIn(s["status"], {"At Risk", "On Track", "Excelling"})
        self.assertEqual(s["days_active"], 30)
        self.assertIsNone(metrics.create_student_summary(self.df, "NOPE"))

    def test_subject_stats_sorted(self):
        ss = metrics.subject_stats(self.df)
        self.assertTrue(ss["avg_performance"].is_monotonic_decreasing)

    def test_linear_trend(self):
        self.assertAlmostEqual(metrics.linear_trend([1, 2, 3, 4], [2, 4, 6, 8]), 2.0)
        self.assertEqual(metrics.linear_trend([1], [1]), 0.0)

    def test_insights(self):
        out = insights.generate_insights(self.df)
        self.assertGreaterEqual(len(out), 8)
        self.assertTrue(all(isinstance(i, str) for i in out))

    def test_forecast(self):
        f = predictive.forecast_cohort(self.df, 7)
        self.assertEqual(len(f), 7)
        self.assertTrue((f["lower"] <= f["predicted"]).all() and (f["predicted"] <= f["upper"]).all())
        self.assertEqual(len(predictive.forecast_students(self.df)), 50)

    def test_model_runs(self):
        m = predictive.train_performance_model(self.df)
        if m:
            self.assertLess(m["mae"], 15)

    def test_simulate_next_day(self):
        n = dg.simulate_next_day(self.df, seed=1)
        self.assertEqual(len(n), len(self.df) + 50)
        self.assertEqual(n["day"].max(), 31)

    def test_charts_and_reports(self):
        with tempfile.TemporaryDirectory() as t:
            charts = viz.save_all(self.df, t, "S001", dpi=50)
            self.assertEqual(len(charts), 7)
            self.assertTrue(all(p.stat().st_size > 1000 for p in charts.values()))
            files = reports.write_all(self.df, t, charts)
            self.assertIn("Insights", files["report_md"].read_text(encoding="utf-8"))

    def test_web_app(self):
        from web.app import app
        c = app.test_client()
        for url in ["/", "/student/S001", "/api/summary", "/api/student/S002",
                    "/chart/overview.png", "/chart/student.png?student=S001",
                    "/chart/trend.png?subject=SQL", "/export/students.csv"]:
            self.assertEqual(c.get(url).status_code, 200, url)
        self.assertEqual(c.get("/student/ZZZ").status_code, 404)
        v = c.post("/api/simulate-day").get_json()["version"]
        self.assertEqual(v, 1)


if __name__ == "__main__":
    unittest.main()
