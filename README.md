# 📊 AI Learning Analytics Dashboard

**Task ID:** AI-LT-008 · Free Online AI & Data Science Internship · Data Alcott Systems
**Task page:** https://www.freeinternships.in/ai-data-science-internship/ai-data-science-internship-learning-analytics-dashboard-ai-lt-008.php

An intelligent visualization system that tracks student learning metrics, progress and performance, finds
patterns, and generates actionable insights. Built with **Python, Pandas, Matplotlib and Seaborn**; no database
(CSV only). Bonus features: interactive Flask web dashboard, real-time updates, report export, predictive
analytics and email reports.

## ✨ Features

| Core | Bonus |
|---|---|
| Learning progress dashboard (per student & cohort) | Interactive web dashboard (Flask) with subject filter & student picker |
| Performance metrics (avg, rank, percentile, trend, consistency) | Real-time updates ("simulate new day" + 10 s live mode) |
| Engagement analysis (distribution, weekday pattern, segments) | Export reports: Markdown, HTML (charts embedded), CSV |
| Trend visualization (7-day rolling averages) | Predictive analytics: 7-day forecast + Random Forest model |
| Subject-wise performance & correlation matrix | Email reports (dry-run `.eml`, or real SMTP) |
| Rule-based insight generation + recommendations | Student status classification: Excelling / On Track / At Risk |

## 📁 Project structure

```
learning-analytics-dashboard/
├── main.py                 # CLI: generate data → analyse → charts → reports
├── config.py               # subjects, thresholds, paths
├── requirements.txt
├── src/
│   ├── data_generator.py   # synthetic data (50 students × 30 days) + next-day simulation
│   ├── data_loader.py      # CSV load/save, validation, cleaning
│   ├── metrics.py          # KPIs, subject stats, trends, student summaries
│   ├── visualizations.py   # all Matplotlib/Seaborn charts
│   ├── insights.py         # insight + recommendation engine
│   ├── predictive.py       # forecasts & ML model
│   ├── reports.py          # text / HTML / CSV export
│   └── email_report.py     # email reports
├── web/
│   ├── app.py              # Flask dashboard + JSON API
│   └── templates/          # base.html, index.html, student.html
├── tests/test_analytics.py # 14 unit tests
├── data/learning_data.csv  # generated dataset
├── outputs/                # charts + reports (generated)
├── screenshots/            # dashboard screenshots
└── docs/                   # project report
```

## 🚀 Setup & run

```bash
git clone <your-repo-url> && cd learning-analytics-dashboard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                     # full pipeline -> outputs/
python web/app.py                  # web dashboard -> http://127.0.0.1:5000
python -m unittest discover -s tests -v   # run tests
```

### CLI options
```bash
python main.py --student S007            # detailed report for one student
python main.py --students 100 --days 60  # bigger dataset
python main.py --csv my_data.csv         # use your own CSV
python main.py --email a@b.com           # dry-run email -> outputs/report_email.eml
python main.py --email a@b.com --send    # really send (set SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD)
```

### Using your own data
CSV columns required: `student_id, day, date, subject, engagement, performance, time_spent`
(optional: `quizzes_completed`). `engagement` and `performance` are 0–100, `time_spent` in minutes.

### Web dashboard routes
| Route | Purpose |
|---|---|
| `/` | Cohort dashboard (`?subject=SQL` to filter) |
| `/student/<id>` | Student report card, progress chart, forecast |
| `/api/summary`, `/api/student/<id>` | JSON KPIs & insights |
| `POST /api/simulate-day` | Append a new day of data (real-time demo) |
| `/export/report.html`, `/export/students.csv` | Downloadable reports |

## 📐 Metrics

* **Performance / Engagement** – mean score (0–100) per student, subject or day.
* **Trend** – slope of a least-squares line through daily performance (points/day).
* **Consistency** – standard deviation of a student's performance (lower = steadier).
* **Status** – *At Risk*: avg < 55 or (declining & avg < 70); *Excelling*: avg ≥ 70 and engagement ≥ 65.
* **Forecast** – linear extrapolation with a 95 % band; Random Forest predicts a session's score from engagement, time, day, quizzes and subject.

All thresholds live in `config.py`.

## 🖼️ Screenshots
See `screenshots/` (overview dashboard, student progress, subject analytics, engagement trend,
engagement analysis, forecast, leaderboard).

## 📝 Notes
* Data is **synthetic** (seeded, reproducible) with realistic structure: per-student ability/motivation,
  subject difficulty, weekend dips, engagement→performance effect.
* Charts use matplotlib's object-oriented `Figure` API so they are thread-safe for the web app.
