# 💳 Consumer Credit-Card Transaction Analytics & Anomaly Dashboard

> Analysing **1,000,000+ credit-card transactions** end-to-end — from raw data in
> **PostgreSQL**, through SQL analytics and a machine-learning fraud model, to an
> interactive dashboard. A complete, reproducible data-analytics project.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat&logo=postgresql&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?style=flat&logo=plotly&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📌 Table of contents
- [What this project does](#-what-this-project-does)
- [Results at a glance](#-results-at-a-glance)
- [Architecture](#-architecture-how-it-all-fits-together)
- [Tech stack & libraries](#-tech-stack--libraries)
- [The dataset](#-the-dataset)
- [How the analysis works (the three layers)](#-how-the-analysis-works-the-three-layers)
- [Machine-learning pipeline](#-machine-learning-pipeline)
- [Results in detail](#-results-in-detail)
- [How it was planned](#-how-it-was-planned-design-decisions)
- [Project structure](#-project-structure)
- [Run it yourself](#-run-it-yourself)
- [Limitations and next steps](#-limitations-and-next-steps)
- [Concepts glossary](#-concepts-glossary)

---

## 🎯 What this project does

A bank's portfolio team needs to answer two questions from a stream of card
transactions: *"How do our customers spend?"* and *"Which transactions look like
fraud?"* This project answers both:

1. **Stores** a million+ transactions in PostgreSQL with a proper indexed schema.
2. **Analyses** spending with SQL — KPIs, monthly trends, merchant-category mix and
   customer segmentation using CTEs and window functions.
3. **Detects fraud** in two escalating layers: an explainable SQL **rule engine**,
   then a supervised **machine-learning model** that beats the rules on both precision and recall.
4. **Visualises** everything in an interactive Streamlit dashboard (rebuildable in
   Tableau / Power BI from the same extracts).

---

## 📊 Results at a glance

| Metric | Value |
|---|---|
| Transactions analysed | **1,026,977** |
| Total spend | **$111.1M** |
| Active cards | 2,000 |
| Overall fraud rate | **1.73%** ($5.37M) |
| SQL rule engine (≥2 rules) on the test window | precision **0.38** · recall **0.33** |
| ML model (top-2% flagged) on the test window | precision **0.61** · recall **0.71** · **PR-AUC 0.73** |

The test window is the most recent 20% of transactions, so the rules and the model
are scored on exactly the same rows. All numbers come from the files committed in
`outputs/`.

![Rules vs ML](assets/rules_vs_ml.png)

---

## 🏗 Architecture (how it all fits together)

```mermaid
flowchart TD
    A[generate_data.py<br/>1M+ synthetic transactions<br/>with real fraud signal] --> B[(PostgreSQL<br/>transactions table + indexes)]
    B --> C[02_analytics.sql<br/>KPIs · trends · segmentation<br/>rule-based anomaly engine]
    B --> D[03_extracts.sql<br/>clean aggregate CSVs]
    A --> E[train_model.py<br/>HistGradientBoosting fraud model]
    C --> F[outputs/ results]
    D --> F
    E --> F
    F --> G[dashboard/app.py<br/>Streamlit + Plotly]
    F --> H[Tableau / Power BI<br/>same extracts]

    style B fill:#1A3A5C,color:#fff
    style G fill:#FF4B4B,color:#fff
    style E fill:#F7931E,color:#fff
```

**The flow in words:** generate data → load into PostgreSQL → run SQL for both
business KPIs and a rule-based fraud screen → train an ML model on the same data →
write all results to `outputs/` → a dashboard reads those results.

---

## 🧰 Tech stack & libraries

| Layer | Tools | Why |
|---|---|---|
| **Database** | PostgreSQL 16 | Industry-standard SQL engine; handles 1M rows with indexes |
| **Data / ETL** | Python, **pandas**, **numpy** | Data generation, feature engineering |
| **Analytics** | SQL — CTEs, window functions (`LAG`, `NTILE`, `OVER`) | Business KPIs & rule engine |
| **Machine learning** | **scikit-learn** (`HistGradientBoostingClassifier`, `LogisticRegression`), **joblib** | Fraud model + persistence |
| **Dashboard** | **Streamlit**, **Plotly** | Interactive, free to host |
| **Packaging** | Docker Compose | One-command PostgreSQL |

---

## 🗂 The dataset

The generator (`src/generate_data.py`) produces a realistic dataset modelled on
the public Kaggle "Sparkov" credit-card fraud dataset: the same kind of fields
(card number, merchant, category, amount, cardholder and merchant locations,
fraud label). The column names differ from Sparkov's (for example
`trans_datetime` instead of `trans_date_trans_time`), and this dataset adds
`customer_id`, `age` and a precomputed `dist_km`, so using the real file needs a
small mapping step first (see [Use real data](#use-real-data)). Sample rows:

| trans_id | trans_datetime | cc_num | category | amt | dist_km | is_fraud |
|:--|:--|--:|:--|--:|--:|--:|
| T00000000 | 2024-01-01 00:00:03 | 4792325648840910 | shopping_pos | 52.14 | 1788.8 | 0 |
| T00000001 | 2024-01-01 00:00:55 | 4928158452551675 | food_dining | 32.32 | 904.6 | 0 |
| T00000002 | 2024-01-01 00:00:57 | 4268127288314122 | gas_transport | 53.63 | 4242.1 | 0 |
| T00000003 | 2024-01-01 00:01:33 | 4872167712260928 | grocery_pos | 51.31 | 1347.3 | 0 |
| T00000004 | 2024-01-01 00:02:21 | 4146031624679945 | grocery_net | 33.76 | 1040.9 | 0 |

**Fraud is not random** — it is generated from interpretable real-world patterns so
a model can genuinely learn it: higher amounts, online ("card-not-present")
categories, late-night hours, distance from home, and rapid bursts of charges on
one card. Legitimate cards burst too: 15,000 normal purchases are followed within
minutes by a second, smaller charge (a split bill, fuel then snacks), so a fast
second charge is a hint rather than proof. About 26% of charges made within
10 minutes of the previous one are fraud.

---

## 🔍 How the analysis works (the three layers)

### Layer 1 — Descriptive KPIs (SQL)
Window functions and CTEs produce the headline numbers: total spend, average
ticket, monthly trend with month-over-month growth (`LAG`), merchant-category mix,
and customer segmentation into spend quartiles (`NTILE(4)` → Platinum/Gold/Silver/Bronze).

![Monthly trend](assets/monthly_trend.png)

### Layer 2 — Rule-based anomaly engine (SQL)
A transparent 0–3 risk score per transaction: **+1 velocity** (another charge on the
same card within 10 min), **+1 amount z-score > 3** (unusually large for that card),
**+1 odd hour** (00:00–04:00). A "distance from home" rule was **tested and dropped**
— legitimate travel made it flag ~60% of transactions. Over all transactions,
requiring ≥2 rules flags 1.4% of volume, of which **39% are fraud** (a 23× lift over
the base rate). On the test window, with card baselines learned from earlier
transactions only, precision is 0.38 and recall 0.33.

![Fraud by hour](assets/hourly_fraud.png)
![Fraud by category](assets/category_fraud.png)

### Layer 3 — Machine-learning model (Python)
A gradient-boosting model scores every transaction 0–1, learning the combined
signal far better than fixed rules.

---

## 🤖 Machine-learning pipeline

```mermaid
flowchart LR
    A[Raw transactions] --> B[Feature engineering<br/>hour · is_night · is_online<br/>log_amt · velocity · z-score]
    B --> C{Time-based split<br/>earliest 80% / latest 20%}
    C -->|train| D[Fit card baseline<br/>on TRAIN only]
    D --> E[HistGradientBoosting<br/>class_weight balanced]
    C -->|test| F[Score unseen<br/>recent transactions]
    E --> F
    F --> G[Evaluate: PR-AUC,<br/>precision/recall @ 2%]

    style C fill:#1A3A5C,color:#fff
    style E fill:#F7931E,color:#fff
```

**Why these choices (each is a deliberate, defensible decision):**
- **Time-based split**, not random — fraud detection predicts the future, so the
  model must never see "future" rows in training (prevents *data leakage*).
- **Card baseline fit on train only** — the per-card mean/std used for the z-score
  feature is learned from training data, then applied to test, so no test
  information leaks back.
- **Class imbalance** (~1.8% fraud) handled with `class_weight="balanced"`, not by
  deleting rows.
- **PR-AUC**, not accuracy — with 98% non-fraud, accuracy is meaningless; precision
  and recall on the rare class are what matter.

---

## 📈 Results in detail

The model holds high precision until ~0.6 recall, then trades off — exactly the
behaviour a fraud team uses to pick a review budget.

![PR curve](assets/pr_curve.png)

The chart shows **permutation importance** for the best model: how much PR-AUC
drops on test data when one input is shuffled. Time since the card's previous
charge matters most, then amount, distance from home and category, matching the
signal built into the data. Demographics such as gender, age and city size add
nothing, as expected, since the generator gives them no link to fraud.
Logistic-regression coefficients are also saved, in `outputs/feature_importance.csv`:

![Feature importance](assets/feature_importance.png)

**The narrative arc:** descriptive KPIs → explainable rules → ML model with higher
precision *and* recall on the same rows. Each layer motivates the next.

`sql/03_extracts.sql` scores the rules on the test window
(`outputs/rules_backtest_test.csv`), and `src/make_charts.py` reads that file and
`outputs/model_metrics.json` to draw `rules_vs_ml.png`. The all-transactions
backtest in `02_analytics.sql` is kept for reference in `outputs/analytics_results.txt`.

---

## 🧭 How it was planned (design decisions)

| Decision | Why |
|---|---|
| Ship a **generator**, not a 150MB CSV | GitHub caps files at 100MB; regenerating data is the professional, reproducible approach |
| Bake **real signal** into fraud | Random labels can't be learned; this makes the model's metrics meaningful and defensible |
| **Rules before ML** | Establishes an explainable baseline and proves *why* ML is needed |
| **Drop the distance rule** | Showed judgement — a rule that flags 60% of legitimate travel is worse than no rule |
| **Streamlit dashboard + Tableau guide** | A runnable, free-to-host artifact, plus a path to reproduce in Tableau/Power BI |

---

## 📁 Project structure

```
Credit-Card-Transaction-Analysis/
├── src/
│   ├── generate_data.py     # build 1M+ transactions with fraud signal
│   ├── train_model.py       # leakage-safe ML fraud model
│   └── make_charts.py       # render the result charts in this README
├── sql/
│   ├── 01_schema.sql        # typed table + indexes
│   ├── 02_analytics.sql     # KPIs, trends, segmentation, rule engine
│   └── 03_extracts.sql      # clean aggregate CSVs for the dashboard
├── dashboard/app.py         # Streamlit + Plotly dashboard
├── outputs/                 # computed results (CSVs, metrics, importances, top-500 scored txns)
├── assets/                  # charts used in this README
├── docker-compose.yml       # one-command PostgreSQL
├── run_all.sh               # end-to-end pipeline
├── tests/test_pipeline.py   # generator and model tests (pytest)
├── requirements.txt
└── LICENSE
```

The trained model (`outputs/fraud_model.joblib`) and the generated data
(`data/transactions.csv`) are not committed; `run_all.sh` recreates them.

---

## ▶️ Run it yourself

### Quick look — dashboard only (Python, no database)
Results are pre-computed and included, so the dashboard runs immediately:
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

### Full rebuild — from raw data
Needs Docker (or your own PostgreSQL) and the `psql` client on your PATH.
```bash
docker compose up -d        # start PostgreSQL 16 on :5432
export PGHOST=localhost PGPORT=5432 PGUSER=postgres PGDATABASE=cards
export PGPASSWORD=...       # the POSTGRES_PASSWORD set in docker-compose.yml
pip install -r requirements.txt
bash run_all.sh             # generate → load → analytics → train model → charts
streamlit run dashboard/app.py
```
Run everything from the repository root, because the scripts use relative paths.

### Tests
```bash
pip install pytest
pytest
```
The tests generate 40,000 transactions in a temporary folder and check that the
generator creates its output folder, that legitimate cards also make fast repeat
charges, and that `train_model.py` writes the metrics, model, top-500 scores and
both importance files.

### Configuration
`run_all.sh` and `psql` read the standard PostgreSQL environment variables:

| Variable | Purpose |
|---|---|
| `PGHOST`, `PGPORT` | Database host and port |
| `PGUSER`, `PGPASSWORD` | Database login (match `docker-compose.yml` when using Docker) |
| `PGDATABASE` | Database name (`run_all.sh` defaults to `cards`) |

The `docker-compose.yml` credentials are local development defaults; change them
before running the database anywhere shared.

### Use real data
To use the Kaggle "Credit Card Transactions Fraud Detection" (Sparkov) data,
download `fraudTrain.csv`, rename its columns to match `sql/01_schema.sql`
(and derive `customer_id`, `age` and `dist_km`), save it as
`data/transactions.csv`, then run `run_all.sh` without its generation step.

---

## 🧭 Limitations and next steps

- **The data is synthetic.** Fraud follows the rules written into the generator, so
  the model's scores show how the pipeline works, not how it would do on a real
  portfolio. The real Sparkov dataset is the natural next test (see *Use real data*).
- **Velocity is still the strongest signal.** Fraud bursts are repeated 2 to 4 times
  while legitimate ones repeat once, so time between charges carries a lot of the
  signal. Real fraud is often slower and more varied.
- **One operating point.** Precision and recall are reported for the top 2% of
  scores. A cost-based threshold, using the value of fraud caught against the cost
  of each review, would fit how a fraud team actually sets its review budget.

---

## 📚 Concepts glossary

- **KPI** — a headline business number (total spend, fraud rate).
- **CTE** (`WITH … AS`) — a named intermediate result that makes big queries readable.
- **Window function** (`LAG`, `NTILE`, `OVER`) — a calculation across rows without
  collapsing them (e.g. month-over-month growth, quartile tiers).
- **Index** — a database structure that makes lookups fast on large tables.
- **z-score** — how many standard deviations a value is from the mean.
- **Precision / Recall** — of what we flagged, how much was fraud / of all fraud,
  how much we caught.
- **PR-AUC** — area under the precision–recall curve; the right metric for rare events.
- **Data leakage** — when a model accidentally sees information it wouldn't have in
  production, inflating its scores.
- **Time-based split** — train on the past, test on the future, to grade honestly.

---

## 📄 License
MIT — free to use and adapt.
