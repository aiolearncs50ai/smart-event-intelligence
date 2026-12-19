# 8-Minute Presentation Script & Judge Q&A — Challenge 20 (iWISE Virtual Finals)

> Target timing: **8 minutes** (leaving 2–5 minutes for judge Q&A). Paced around the live `EVT-121` story (`0–2 min` Problem & Data -> `2–4 min` Core Pipeline -> `4–7 min` Live Dashboard Demo -> `7–8 min` Limitations & AI Disclosure) so theory never crowds out the demo.

---

## Slide-by-Slide Structure (8 Minutes)

### Part 1 (0:00 – 2:00): Problem & Honest Dual-Dataset Strategy
- **Slide 1 — Asymmetric Operational Risk (0:00 – 0:50):**
  - **Hook:** "When 100 people register for a workshop, 100 people rarely show up." Overestimating wastes catering/venue budget; underestimating triggers turn-aways or wasted waitlist capacity.
  - **Core Output:** Calibrated individual probabilities $p_i$, balanced `Attend / Not Attend` calls, actionable outreach tiers, and uncertainty-aware headcount bands before the event.
- **Slide 2 — Transparent Provenance (0:50 – 2:00):**
  - **Simulated Educational Benchmark (`educational_events.csv`):** `14,075` synthetic registrations across `150` events modeling educational attributes missing in public datasets (room capacities, waitlists, ticket prices, calendar invites, email opens) at a **T-24h / T-48h cutoff**.
  - **Real-World Proof (`medical_noshow.csv`, Kaggle):** `110,527` real appointments across `1,722+` sessions (`24,379` repeat visitors), proving our pipeline generalizes on noisy real behavior—plus an **Advance-Only (`lead >= 1d`)** track isolating `34.9%` same-day walk-ins (`95.4%` attendance) and SMS selection bias.

### Part 2 (2:00 – 4:00): Three Core Technical Pillars
- **Slide 3 — Pillar 1: Zero-Leakage Causal Features (2:00 – 2:50):**
  - Chronological event splits (`temporal_event_split`, `intra_event_registration_split`) and strictly earlier history (`event_datetime < current_event_datetime`) with Bayesian smoothing, verified by `test_causal_history_zero_future_leakage`.
- **Slide 4 — Pillars 2 & 3: Calibrated Odds + Overdispersed Poisson-Binomial (2:50 – 4:00):**
  - 5 classifiers via 5-fold `GroupKFold`: regularized `Logistic Regression + Isotonic` wins (`ROC-AUC = 0.757` educational / `0.726` medical; `ECE = 0.0245` / `0.0259`).
  - **Note on F1 vs. All-Attend:** Because 64–82% attend, predicting `'Attend'` for everyone inflates F1 (`0.898` medical) with zero information (`Bal. Acc = 0.500`, `MCC = 0.000`); tuning on **Balanced Accuracy** (`0.672`, `MCC = 0.280`) ensures real separation while capacity uses calibrated probabilities directly.
  - **Cost Reduction vs. Realistic Static Historical Rate (`2.5x` overflow / `1.0x` empty seat):** **`~40.9%`** lower cost on educational events (`12.62` vs. `21.37`) and **`~35.0%`** lower cost on real medical sessions (`4.82` vs. `7.41`).

### Part 3 (4:00 – 7:00): Live Interactive Demo Around `EVT-121` (`reports/dashboard.html`)
*(Keep a pre-recorded backup screen-capture video ready per competition best practices.)*
1. **Capacity Simulator (`EVT-121` — MLOps Webinar, 4:00 – 5:15):** Show `EVT-121` (`capacity 152`, `190` regs = `152` confirmed + `38` waitlisted). Model forecasts **`140.17` attendees** (`80%` CI: `123–158`) and recommends **promoting `19` from waitlist** (`actual turnout = 143`, error `2.83`). Slide **Waitlist Promotions** to `19` and sweep **Overflow Penalty** (`2.5x` -> `4.0x+`) to watch the SVG distribution and recommendation update live.
2. **Participant Tiers & Live Explainability Tester (5:15 – 6:20):** Switch to Tab 3 (`Live Tester`), toggle `Calendar Invite` / `Registration Status` / `Reminder Open Rate`, and show both the calibrated probability/action tier **and the live Local Feature Explanation bar chart** (Top 3 positive vs. negative drivers in real time).
3. **Batch CSV Uploader (6:20 – 7:00):** In Tab 4, click *Download Sample Event CSV* (or upload a prepared upcoming event CSV) -> score every participant in-browser and export recommendations.

### Part 4 (7:00 – 8:00): Honest Limitations, Reproducibility & Rule 6.5 AI Disclosure
- **Limitations & Production Roadmap:**
  1. `educational_events.csv` is simulated; production deployment re-trains on real organizational logs.
  2. In `unseen_regs` (late `20%` tail rich in waitlists), queue shift yields `ECE = 0.130` and `65.3% / 83.3%` coverage where `Mean Only` edges out buffered provisioning on mean cost (`3.46` vs. `3.74`)—**yet Smart Buffer cuts overflow event rate by `56.7%` (`8.7%` vs. `20.0%`) and wins on cost whenever overflow penalty exceeds `3.93x`**.
  3. Validation $\hat{\phi}$ reaches the `[1.0, 6.0]` cap on educational events (reflecting unobserved correlated event-level shocks; future roadmap: Conformal intervals + T-24h weather/calendar feeds).
  4. `Advance-Only` medical `ROC-AUC = 0.601` reflects a minimal-feature floor when clinical logs lack invite/email engagement signals.
- **Reproducibility & AI Disclosure (Rule 6.5):** Pre-trained `.joblib` models (`artifacts/models/`, ~65 KB) + `python -m smart_event.cli serve --port 8000` (REST API `/api/predict` + Dashboard) + `python -m smart_event.cli run-all` + `8/8` passing `pytest` tests in CI. State explicitly that **Antigravity (Hydrogen model only)** assisted with Python scaffolding, HTML/SVG dashboard UI, and formatting, while the team owns framing, leakage/bias audits, and independent verification.

---

## Rapid-Fire Judge Q&A (Concise Answers)

1. **"Why did simple Logistic Regression beat XGBoost/LightGBM?"**
   Once strong causal and engagement features (`calendar_invite_status`, `reminder_open_rate`, Bayesian prior, log lead time) are engineered, a regularized linear boundary generalizes more smoothly across unseen future events without overfitting event-specific noise.
2. **"Why is your educational dataset simulated?"**
   Public datasets rarely publish room capacity, waitlists, and calendar invites together due to privacy. We explicitly label `educational_events.csv` as simulated and validate our exact pipeline on 110,527 real-world records (`medical_noshow.csv`) to prove real behavioral generalization.
3. **"Why is your F1 lower than the All-Attend baseline?"**
   Because 64–82% of registrants attend, predicting `Attend` for everyone gets a high F1 (`0.898` on medical data) while carrying zero information (`Bal. Acc = 0.500`, `MCC = 0.000`). We intentionally tune thresholds for **Balanced Accuracy**, report **Balanced Accuracy** and **MCC** as primary classification metrics, and use calibrated probabilities directly for capacity decisions.
4. **"How does `Poisson-Binomial` differ from a regular Binomial, and why did $\hat{\phi}$ hit `6.0`?"**
   Binomial assumes every registrant has the exact same attendance probability $p$. Poisson-Binomial models heterogeneous probabilities $\{p_1, \dots, p_M\}$ per individual, and $\hat{\phi}$ (clipped at `[1.0, 6.0]`) captures correlated event-level shocks (weather, transit, exam conflicts) not observable in individual records; in production, Conformal prediction or T-24h weather feeds can tighten those intervals.
5. **"Why is `Advance-Only` AUC `0.601`, and why does `Mean Only` beat `Smart Buffer` on `unseen_regs` cost?"**
   Kaggle clinical data lacks pre-event engagement features (calendar invites, email opens, paid tickets), making `0.601` a minimal-feature real-world floor. On `unseen_regs`, `Smart Buffer` cuts the overflow event rate by `56.7%` (`8.7%` vs. `20.0%`) and becomes cheaper overall whenever overflow penalty exceeds `3.93x` empty-seat cost.
6. **"What did AI tools help with vs. what does your team own?"**
   We explicitly disclose **Antigravity (Hydrogen model only)** for modular code scaffolding, HTML dashboard generation, and documentation formatting; our team designed the problem formulation, verified zero-leakage splits, audited data anomalies, interpreted trade-offs/limitations, and can walk through every line of code.
