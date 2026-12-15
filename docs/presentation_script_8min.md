# 8-Minute Presentation Script & Judge Q&A — Challenge 20 (iWISE Virtual Finals)

> Target timing: **8 minutes** (leaving 2–5 minutes for judge Q&A). Designed so any team member can explain every component clearly without reading walls of text.

---

## Slide-by-Slide Structure (8 Minutes)

### Slide 1 — The Operational Problem & Asymmetric Cost (0:00 – 0:50)
- **Hook:** "When 100 people register for a workshop, 100 people almost never show up."
- **Two-Sided Risk:**
  - Overestimating attendance wastes venue space, catering, and instructor bandwidth.
  - Underestimating attendance causes room overflow (turn-aways) or leaves seats empty when waitlisted students could have been promoted.
- **Core Objective:** Deliver calibrated attendance probabilities $p_i$, meaningful `Attend / Not Attend` predictions, event-level headcount forecasts with uncertainty bands, and cost-aware capacity actions before the event.

### Slide 2 — Dual-Dataset Strategy & Honest Data Provenance (0:50 – 1:50)
- **Complete Transparency:**
  - **Simulated Educational Benchmark (`educational_events.csv`):** 14,075 registrations across 150 events; explicitly built to model domain features unavailable in public datasets (fixed room capacity, waitlists, ticket pricing, calendar invite responses, email open rates).
  - **Real-World Empirical Evidence (`medical_noshow.csv`, Kaggle):** 110,527 real human appointments across 1,722+ sessions (24,379 repeat visitors), proving our pipeline works on messy real-world attendance behavior.
- **Key EDA Insight:** 34.9% of medical visits are same-day walk-ins (95.4% show-up), which inflates overall metrics and masks SMS selection bias — so we also evaluate an **Advance-Only (`lead >= 1d`)** track.

### Slide 3 — Zero-Leakage Causal Feature Engineering (1:50 – 2:50)
- **What fails in naive solutions:** Computing a participant's average attendance rate across the whole CSV leaks future attendance outcomes.
- **Our Fix:**
  - Strict chronological event splits (`temporal_event_split` for unseen future events; `intra_event_registration_split` for unseen late signups).
  - Strictly causal history (`event_datetime < current_event_datetime`) with Bayesian smoothing for cold-start newcomers.
  - Verified by an automated invariance unit test (`test_causal_history_zero_future_leakage`).
- **Operational Cutoff Note:** Engagement features (`reminder_emails_opened`, `calendar_invite_status`) represent a **T-24h / T-48h pre-event decision snapshot**.

### Slide 4 — Modeling, Calibration & Why Thresholding Matters (2:50 – 4:00)
- **5 Models Benchmarked via 5-Fold `GroupKFold`:** Logistic Regression, XGBoost, Random Forest, LightGBM, HistGradientBoosting.
- **Why Calibrated Probabilities Matter More Than Raw Binary F1:**
  - On imbalanced datasets (74–82% attendance), predicting "Attend" for everyone gives a high F1 (`0.898` on medical data) with **zero predictive information** (`Bal. Acc = 0.500`, `MCC = 0.000`).
  - Because we intentionally optimize our binary threshold on **Balanced Accuracy** (`0.672`, `MCC = 0.280`) to actually separate attendees from no-shows, model F1 (`0.583` medical) drops below the trivial All-Attend F1 (`0.898`) as a deliberate trade-off—while capacity forecasts use **Isotonic-calibrated** continuous probabilities directly (`ECE = 0.0245` educational / `0.0259` real-world).

### Slide 5 — Poisson-Binomial Aggregation, Overdispersion & Cost Savings (4:00 – 5:10)
- **From Individual Odds to Event Distribution:** Summing binary `0/1` predictions biases counts; summing calibrated probabilities $\sum \hat{p}_i$ is unbiased, and exact **Poisson-Binomial DP + empirical overdispersion ($\hat{\phi}$)** produces 80%/95% prediction intervals.
- **Fair Cost Comparison (`overflow_cost = 2.5x`, `empty_seat_cost = 1.0x`):**
  - Compared against the realistic **Static Historical Rate** baseline (not just 100%-attendance):
    - **Educational (30 unseen events):** `12.62` vs. `21.37` (**~41% lower operational cost**).
    - **Real Medical Sessions (344 unseen sessions):** `4.82` vs. `7.41` (**~35% lower operational cost**).

### Slide 6 — Live Interactive Demo (`reports/dashboard.html`) (5:10 – 6:50)
*(Keep a pre-recorded backup screen-capture video ready per competition best practices.)*
1. Show **Capacity Simulator**: adjust capacity, waitlist promotions, and reminder lift -> watch the SVG attendance distribution and overflow risk $P(N > C)$ update live.
2. Show **Action Tiers**: `Committed` ($\ge 75\%$), `Persuadable` ($40\text{--}75\%$, target reminders), `High Risk` ($< 40\%$, waitlist backfill).
3. Show **Batch CSV Uploader** in Tab 4: click *Download Sample Event CSV* (or upload a prepared CSV) -> instantly score every participant and generate event capacity recommendations in the browser.

### Slide 7 — Honest Limitations & Practical Impact (6:50 – 7:40)
- **Limitations (Transparency Strengthens Rigor):**
  1. `educational_events.csv` is simulated; real organizational deployment requires re-training on local registration logs.
  2. In `unseen_regs` (the late 20% tail rich in waitlisted signups), queue distribution shift raises `ECE` (~0.13) and lowers coverage (65%/83%), where `Mean Only` yields slightly lower mean cost than buffered provisioning (3.46 vs. 3.74) at higher overflow risk.
  3. Validation overdispersion $\hat{\phi}$ is clipped at `[1.0, 6.0]` for numerical stability (reaching `6.0` on educational events).
  4. `Advance-Only` medical `ROC-AUC` (`0.601`) reflects limited clinical predictors when same-day walk-ins are excluded.

### Slide 8 — Reproducibility, Team Knowledge & Rule 6.5 AI Disclosure (7:40 – 8:00)
- Pre-trained `.joblib` models (`artifacts/models/`, ~65 KB) work out-of-the-box for `predict-csv`, and `python -m smart_event.cli run-all` reproduces all 4 tracks, figures, metrics, and HTML deliverables (`pytest tests/ -v` passes 6/6 automated tests).
- **Transparent AI Disclosure (Rule 6.5):** State explicitly that **Antigravity AI Coding Assistant** assisted with modular Python scaffolding, HTML/SVG dashboard UI code, and report formatting, while our team designed the problem framing, audited walk-in/SMS biases and leakage constraints, calibrated trade-offs, verified all 6 `pytest` checks and outputs independently, and owns every line in live Q&A.

---

## Rapid-Fire Judge Q&A (Concise Answers)

1. **"Why did simple Logistic Regression beat XGBoost/LightGBM?"**
   Once strong causal and engagement features (`calendar_invite_status`, `reminder_open_rate`, Bayesian prior, log lead time) are engineered, a regularized linear boundary generalizes more smoothly across unseen future events without overfitting event-specific noise.
2. **"Why is your educational dataset simulated?"**
   Public datasets rarely publish room capacity, waitlists, and calendar invites together due to privacy. We explicitly label `educational_events.csv` as simulated and validate our exact pipeline on 110,527 real-world records (`medical_noshow.csv`) to prove real behavioral generalization.
3. **"If 80% of people show up, doesn't predicting 'Attend' for everyone give high F1?"**
   Yes—that's exactly why we switched threshold optimization to **Balanced Accuracy**, report **MCC** and the **All-Attend baseline** side-by-side, and use calibrated probabilities directly for capacity planning.
4. **"How does `Poisson-Binomial` differ from a regular Binomial?"**
   Binomial assumes every registrant has the exact same attendance probability $p$. Poisson-Binomial models heterogeneous probabilities $\{p_1, \dots, p_M\}$ per individual, and our validation overdispersion factor $\hat{\phi}$ accounts for shared event-level shocks like weather or exams.
5. **"What did AI tools help with vs. what does your team own?"**
   We clearly disclose AI assistance used for modular code scaffolding, HTML dashboard generation, and documentation formatting; our team designed the problem formulation, verified zero-leakage splits, audited data anomalies, interpreted trade-offs/limitations, and can walk through every line of code.
