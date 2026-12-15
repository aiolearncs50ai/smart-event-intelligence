# Smart Event Intelligence — Attendance Prediction & Capacity Management (Challenge 20)

An end-to-end machine learning, probability calibration, and stochastic capacity optimization system built for **Challenge 20 (Smart Event Intelligence)**. Before an event takes place, the system estimates calibrated attendance probabilities for each registered participant, classifies attendance status (`Attend` / `Not Attend`), assigns operational action tiers, aggregates individual probabilities into uncertainty-aware event headcount distributions, and recommends cost-optimal capacity and waitlist actions.

---

## Architecture Overview

```mermaid
flowchart LR
    D["Dual Datasets<br/>(Simulated Educational &amp; Real Kaggle)"] --> A["Canonical Schema &amp; Adapters<br/>(schema.py / adapters.py)"]
    A --> B["Temporal Splits &amp; Strictly Causal History<br/>(splits.py / engineering.py)"]
    B --> C["5 Classifiers + GroupKFold OOF Calibration<br/>(train.py / calibration.py)"]
    C --> I["Individual Outputs<br/>p_i, Attend/Not Attend, Action Tiers &amp; SHAP"]
    I --> P["Poisson-Binomial DP + Overdispersion (phi)<br/>(planner.py)"]
    P --> O["Event Forecast, 80%/95% CI, P(Overflow)<br/>&amp; Waitlist / Venue Recommendations"]
    O --> R["Standalone HTML Dashboard &amp; Reports<br/>(dashboard.html / reports)"]
```

---

## Dual-Dataset Strategy & Honest Data Provenance

Because no official dataset is published publicly for Challenge 20, we combine two clearly separated datasets:

### 1. Simulated Educational Dataset (`data/raw/educational_events.csv`)
- **Provenance:** **Simulated (domain-faithful synthetic benchmark)** generated via `src/smart_event/data/generator.py` to model educational event attributes unavailable together in public datasets (fixed room capacities, waitlists, ticket pricing, calendar invite responses, and email open rates).
- **Scale:** `14,075` registrations × `30` columns across `150` chronological events (`3,654` unique participants; overall attendance rate `63.94%`).
- **Operational Snapshot Note:** Engagement features (`reminder_emails_opened`, `calendar_invite_status`) reflect a **T-24h / T-48h pre-event operational cutoff** prior to event start.

### 2. Real-World Empirical Benchmark (`data/raw/medical_noshow.csv`)
- **Provenance:** **Real-world public dataset** — [Kaggle Medical Appointment No-Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (`110,527` real appointments × `14` columns; `62,299` unique `PatientId`s with `24,379` repeat visitors; `1,722` `AppointmentDay × Neighbourhood` sessions $\ge 10$ registrations; overall attendance rate `79.81%`).
- **Cleaning Applied:** Removes `6` invalid rows (`5` with `ScheduledDay > AppointmentDay` and `1` with `Age < 0`).
- **Key Empirical Findings:**
  - **Same-Day vs. Advance Regime:** `34.9%` of records are same-day walk-ins (`lead_days = 0`, `95.4%` attendance), whereas advance bookings (`lead_days >= 1`, `65.1%`) have `71.5%` attendance (`28.5%` no-show). We explicitly evaluate **both** full sessions and **Advance-Only (`lead >= 1d`)** tracks.
  - **SMS Selection Bias:** Raw `SMS_received` shows negative correlation ($r = -0.126$) because same-day walk-ins never receive SMS reminders; stratifying by `lead_days >= 1` isolates this confounding.

---

## Core Engineering & Modeling Methodology

1. **Zero-Leakage Causal Feature Engineering (`src/smart_event/features/engineering.py`):**
   - Historical counts and Bayesian-smoothed attendance rates (`bayesian_prior_attendance_rate`) are computed strictly from events occurring **earlier** (`event_datetime < current_event_datetime`).
   - Verified via an automated invariance unit test (`test_causal_history_zero_future_leakage`).
2. **Multi-Model Benchmarking & OOF Calibration (`src/smart_event/models/`):**
   - Compares **Logistic Regression**, **XGBoost**, **Random Forest**, **LightGBM**, and **HistGradientBoosting** using 5-fold `GroupKFold` grouped by `event_id`.
   - Applies **Isotonic Regression** / **Platt Scaling** strictly on out-of-fold predictions (`ECE < 3%` on temporal holdouts).
3. **Why Calibrated Probabilities & Balanced Thresholding Matter:**
   - Optimizing binary thresholds on F1 alone under class imbalance (63–82% positive) collapses classifiers toward predicting "Attend" for almost everyone. We optimize binary thresholds on **`balanced_accuracy`** and report **Balanced Accuracy**, **MCC**, and the **All-Attend F1 baseline** transparently, while aggregating continuous calibrated probabilities directly for capacity decisions.
4. **Probabilistic Capacity & Actionable Tiers (`src/smart_event/capacity/planner.py`):**
   - Computes exact **Poisson-Binomial** headcount distributions via dynamic programming adjusted for empirical validation **overdispersion ($\hat{\phi}$)**.
   - Assigns each registrant to an actionable outreach tier: `Committed` ($p \ge 0.75$), `Persuadable (Target Reminder)` ($0.40 \le p < 0.75$), or `High Risk (Waitlist Buffer)` ($p < 0.40$).

---

## Verified Benchmark Results

### Evaluation Across All 4 Tracks (`threshold_metric = balanced_accuracy`)

| Evaluation Track | Data Type | Best Model + Calibration | ROC-AUC | Bal. Acc (vs 0.50) | MCC | F1 (All-Attend F1) | ECE | Event MAE | 80% / 95% PICP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Educational — 30 Unseen Events** | Simulated | `logistic_regression` + `isotonic` | `0.757` | `0.678` | `0.345` | `0.698` (`0.770`) | `0.0245` | `8.99` | `80.0% / 96.7%` |
| **Educational — Unseen Registrations** | Simulated | `logistic_regression` + `isotonic` | `0.735` | `0.660` | `0.334` | `0.737` (`0.724`) | `0.1299` | `3.06` | `65.3% / 83.3%` |
| **Medical Benchmark — 344 Sessions** | Real (Kaggle) | `logistic_regression` + `isotonic` | `0.726` | `0.672` | `0.280` | `0.583` (`0.898`) | `0.0259` | `3.20` | `84.6% / 97.1%` |
| **Medical Advance-Only (`lead >= 1d`, 313 Sessions)** | Real (Kaggle) | `logistic_regression` + `isotonic` | `0.601` | `0.565` | `0.125` | `0.756` (`0.851`) | `0.0271` | `3.05` | `85.0% / 97.1%` |

### Cold-Start vs. Repeat Participant Breakdown

| Track | Cold-Start (`Count` / `ROC-AUC` / `Bal. Acc` / `ECE`) | Repeat (`Count` / `ROC-AUC` / `Bal. Acc` / `ECE`) |
|---|---|---|
| Educational (Unseen Events) | `204` / `0.687` / `0.631` / `0.0753` | `2,657` / `0.764` / `0.683` / `0.0315` |
| Medical Benchmark (All Sessions) | `9,249` / `0.736` / `0.698` / `0.0284` | `12,894` / `0.716` / `0.654` / `0.0242` |

### Operational Capacity Cost Savings (`overflow_cost = 2.5`, `empty_seat_cost = 1.0`)

Compared fairly against the realistic **Static Historical Rate** policy (as well as Naive 100% and Mean Only):

| Track | Static Historical Rate | Smart Mean Only (`E[N]`) | Smart Calibrated + Buffer | Savings vs. Static Rate |
|---|---:|---:|---:|---:|
| **Educational (30 Unseen Events)** | `21.37` (`641.0` total) | `17.00` (`510.0` total) | **`12.62`** (`378.5` total) | **~40.9%** |
| **Educational (Unseen Registrations)** | `4.61` (`691.5` total) | **`3.46`** (`519.5` total) | `3.74` (`561.0` total) | **~18.9%** (`Mean Only`: ~24.9%) |
| **Medical Benchmark (344 Real Sessions)** | `7.41` (`2550.0` total) | `6.89` (`2368.5` total) | **`4.82`** (`1658.5` total) | **~35.0%** |

---

## Honest Limitations & Methodological Scope

1. **Simulated Educational Data:** `educational_events.csv` is simulated to reflect educational event mechanics; real-world organizational deployment requires training on actual institutional registration logs.
2. **Intra-Event Queue Shift (`unseen_regs`):** Evaluating the late 20% tail within events involves higher waitlist concentration, raising `ECE` (`0.130`) and lowering coverage (`65.3% / 83.3%`), where `Mean Only` achieves slightly lower mean cost than buffered provisioning (`3.46` vs. `3.74`) at higher overflow rate (`20%` vs. `9%`).
3. **Overdispersion Cap:** Empirical dispersion $\hat{\phi}$ is clipped to `[1.0, 6.0]` for numerical stability; correlated shocks in the simulated educational data hit the `6.0` cap.
4. **Advance-Only Clinical Predictability:** Removing same-day walk-ins (`34.9%`) in the medical dataset yields `ROC-AUC = 0.601`, reflecting limited clinical predictors when walk-in status is absent.

---

## Project Structure & Quickstart

```text
├── .github/workflows/ci.yml              # GitHub Actions CI running pytest
├── configs/default.yaml                  # Pipeline, split, calibration & cost parameters
├── data/raw/educational_events.csv       # Simulated educational benchmark (14,075 rows)
├── docs/
│   ├── iwise_submission_brief.md         # iWISE portal submission answers & AI disclosure
│   └── presentation_script_8min.md       # 8-minute slide structure & judge Q&A
├── notebooks/01_eda_and_data_audit.ipynb # Executed English EDA & integrity audit notebook
├── reports/
│   ├── dashboard.html                    # Interactive offline dashboard + Live Tester + CSV Upload
│   ├── final_modeling_report_en.html     # Full benchmark & calibration report (English)
│   └── presentation_analysis_guide_en.html
├── src/smart_event/                      # Modular Python package
└── tests/test_pipeline.py                # 6 automated unit & integration tests
```

```powershell
# Activate environment & run full test suite (6/6 passing)
.venv\Scripts\activate
pytest tests/ -v

# Reproduce all 4 tracks, figures, metrics, reports & dashboard from scratch
python -m smart_event.cli run-all

# Score an unseen targetless event CSV adhering to the canonical schema
python -m smart_event.cli predict-csv --input-csv path\to\upcoming_event.csv
```

## AI Tools & Attribution Disclosure
In accordance with competition transparency guidelines, AI coding assistants were used to accelerate modular Python scaffolding, HTML/SVG dashboard generation, and documentation formatting. All problem framing, dataset auditing, zero-leakage temporal validation design, metric trade-off verification, and limitation analyses were reviewed and validated by the project authors.
