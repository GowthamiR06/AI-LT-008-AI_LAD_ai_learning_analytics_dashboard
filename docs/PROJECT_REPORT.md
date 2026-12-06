# Project Report – AI Learning Analytics Dashboard (AI-LT-008)

**Intern:** Gowthami R **Student code:** DAS014515 **Organisation:** Data Alcott Systems

## 1. Objective
Build a Python dashboard that tracks and visualises student learning metrics (performance, engagement,
study time, progress), analyses learning patterns and generates actionable insights.

## 2. Approach
1. **Data** – 50 students × 30 days (1,500 records) generated with a seeded NumPy generator. Each student has an
   ability, motivation and learning rate; subjects differ in difficulty; weekends lower engagement; performance is
   partly driven by engagement. Stored as CSV (no database). Validation checks missing values, duplicates and range errors.
2. **Metrics** – overall KPIs, subject statistics, 7-day rolling trends, weekday patterns, correlation matrix,
   per-student summary (rank, percentile, trend, consistency, best/weakest subject, status).
3. **Visualisation** – Matplotlib + Seaborn: overview dashboard, student progress, subject analytics,
   engagement trend, engagement analysis, forecast, leaderboard.
4. **Insights** – threshold and statistical rules (performance level, engagement level, subject gap,
   correlation strength, trend slope, weekday effect, at-risk count, most improved) plus recommendations.
5. **Bonus** – Flask web dashboard with subject filter, student picker, live updates; HTML/Markdown/CSV export;
   linear forecast + Random Forest model; email report.

## 3. Results (seed 42)
* Avg performance ≈ 66 %, avg engagement ≈ 60 %, ≈ 1,426 study hours.
* Best subject SQL (≈72 %), weakest Deep Learning (≈60 %) – a ~12-point gap.
* Engagement–performance correlation r ≈ 0.41 (moderate); study time alone is weaker (r ≈ 0.26).
* Cohort performance rises ≈ +0.12 points/day; engagement is lowest on weekends.
* 10 students flagged At Risk, 9 Excelling.
* Random Forest R² ≈ 0.2, MAE ≈ 10 points; engagement is the top driver. The modest R² is expected because
  session scores include random noise; the model is used to rank drivers, not to grade individuals.

## 4. Visualisation choices
| Chart | Why |
|---|---|
| Line + rolling average | shows direction while smoothing daily noise |
| Horizontal bars | easy comparison of subjects with long labels |
| Scatter + regression | shows the engagement → performance relationship |
| Heatmaps | correlation matrix and weekday pattern at a glance |
| Pie / scatter segments | cohort composition and who needs help |
| Forecast with band | communicates prediction uncertainty |

## 5. Testing
14 unit tests cover data generation, validation/cleaning, CSV round-trip, metrics, trend maths, insights,
forecasts, simulation, chart/report creation and every web route. All pass.

## 6. Limitations & future work
Data is synthetic; real LMS data (logins, quiz attempts, forum activity) would improve insight quality.
Future work: authentication, database back-end, per-course dashboards, scheduled email delivery.

## 7. Conclusion
The dashboard meets all core requirements and the bonus features, and turns raw learning data into clear
visuals, student-level reports and recommended actions.
