"""AI Learning Analytics Dashboard - command line runner (Task AI-LT-008).

Examples
    python main.py                      # generate data, build every chart + report
    python main.py --student S007       # focus the student report/chart on S007
    python main.py --csv my_data.csv    # analyse your own CSV
    python main.py --email you@x.com    # also produce an email (dry-run unless --send)
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")

import config
from src import (data_generator, data_loader, email_report, insights, metrics,
                 predictive, reports, visualizations)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", type=int, default=config.N_STUDENTS)
    ap.add_argument("--days", type=int, default=config.N_DAYS)
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--csv", help="analyse this CSV instead of generating data")
    ap.add_argument("--student", help="student id for the detailed report (default: top student)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    ap.add_argument("--email", help="recipient for the emailed report")
    ap.add_argument("--send", action="store_true", help="really send the email via SMTP")
    a = ap.parse_args()

    # 1. data ---------------------------------------------------------
    if a.csv:
        df = data_loader.load_csv(a.csv)
    else:
        df = data_generator.generate_learning_data(a.students, a.days, a.seed)
        print(f"✅ Data saved to {data_loader.save_csv(df)}")
    q = data_loader.validate_data(df)
    print(f"🔍 Data quality: {q}")
    if not q["is_valid"]:
        df = data_loader.clean_data(df)
        print("🧹 Cleaned data")

    # 2. insights -----------------------------------------------------
    print("\n💡 Learning Insights\n" + "=" * 50)
    for i in insights.generate_insights(df):
        print("  " + i)

    # 3. student summaries --------------------------------------------
    sid = a.student or metrics.all_student_summaries(df).index[0]
    print("\n" + reports.student_report(df, sid))
    print("\n👥 Other students")
    for other in metrics.all_student_summaries(df).index[1:4]:
        s = metrics.create_student_summary(df, other)
        print(f"  {other}: perf {s['avg_performance']}%  best {s['best_subject']}  weakest {s['weakest_subject']}")

    # 4. predictive ---------------------------------------------------
    m = predictive.train_performance_model(df)
    if m:
        print(f"\n🔮 Performance model: R²={m['r2']}  MAE={m['mae']}")
        print("   Top drivers:", ", ".join(f"{k} ({v})" for k, v in m["importances"].head(3).items()))

    # 5. charts + reports ---------------------------------------------
    print("\n🎨 Rendering charts ...")
    charts = visualizations.save_all(df, a.out, sid)
    for n, p in charts.items():
        print(f"  ✅ {p}")
    files = reports.write_all(df, a.out, charts)
    print("\n📄 Reports:")
    for n, p in files.items():
        print(f"  ✅ {p}")

    if a.email:
        msg = email_report.build_message(a.email, "Learning Analytics Report",
                                         reports.generate_report(df),
                                         files["report_html"].read_text(encoding="utf-8"),
                                         [charts["overview_dashboard"], files["student_summaries"]])
        print("\n📧", email_report.deliver(msg, a.out, a.send))

    print("\n🎉 Done. Web dashboard: python web/app.py  ->  http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
