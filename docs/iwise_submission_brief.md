# iWISE Submission Brief — Challenge 20: Smart Event Intelligence

> Fill in your Team Registration ID, Team Name, and Team Leader / Member Roles before pasting into the iWISE submission portal.

## Team Information
- **Team Registration ID:** `<YOUR_TEAM_REGISTRATION_ID>`
- **Team Name:** `<YOUR_TEAM_NAME>`
- **Team Leader & Contact:** `<YOUR_NAME> (<YOUR_EMAIL>)`
- **Team Member Roles:** `<LIST_TEAM_MEMBERS_AND_SPECIFIC_CONTRIBUTIONS>`
- **Challenge Category:** iTECH — AI & Web Programming Challenge (Challenge 20: Smart Event Intelligence — Attendance Prediction and Capacity Management)

## Project Title
**Smart Event Intelligence: Calibrated Attendance Prediction and Uncertainty-Aware Capacity Optimization**

## Concise Project Summary
An end-to-end machine learning and interactive web-based capacity management system that estimates calibrated attendance probabilities for registered participants before an event begins, classifies registrants into `Attend` / `Not Attend` and actionable outreach tiers, and aggregates probabilities via an overdispersed Poisson-Binomial model to quantify headcount uncertainty and reduce operational venue costs.

## Problem Statement
Educational institutions face a persistent gap between event registrations and actual turnout. Overestimating attendance wastes venue capacity, catering, and instructor resources, whereas underestimating turnout causes room overflow or missed opportunities to promote waitlisted applicants.

## Proposed Solution & Main Features
1. **Leakage-Free Causal Feature Engineering:** Computes participant attendance history strictly from prior events (`event_datetime < current_event_datetime`) with Bayesian smoothing for cold-start newcomers, evaluated at a T-24h/T-48h pre-event operational snapshot.
2. **Calibrated Probability Estimation & Meaningful Thresholding:** Benchmarks 5 models (`LogisticRegression`, `XGBoost`, `Random Forest`, `LightGBM`, `HistGradientBoosting`) via 5-fold `GroupKFold` and applies out-of-fold `Isotonic` calibration (`ECE = 0.0245` educational; `0.0259` real-world). Binary `Attend / Not Attend` thresholds are tuned on **Balanced Accuracy** (`0.678` educational, `0.672` real-world) and verified with **MCC** alongside an explicit All-Attend baseline.
3. **Uncertainty-Aware Capacity & Waitlist Optimization:** Aggregates individual probabilities with dynamic-programming **Poisson-Binomial** distributions and empirical validation overdispersion ($\hat{\phi}$), achieving **~41% operational cost reduction** on simulated educational events (`12.62` vs. `21.37` static historical rate) and **~35% reduction** on real-world sessions (`4.82` vs. `7.41` static historical rate).
4. **Actionable Tiers & Interactive Offline Web Dashboard (`reports/dashboard.html`):** Classifies registrants into `Committed`, `Persuadable (Target Reminder)`, and `High Risk (Waitlist Buffer)`, and provides a What-If Capacity Simulator, Live Single-Participant Tester, and Batch CSV Uploader directly in the browser.

## Datasets & External Sources (Transparent Provenance)
- **Simulated Educational Benchmark (`data/raw/educational_events.csv`):** 14,075 synthetic registrations across 150 events generated via `src/smart_event/data/generator.py` to model educational event attributes (room capacities, waitlists, ticket pricing, calendar invite responses, email open rates). Explicitly documented as simulated data.
- **Real-World Empirical Benchmark (`data/raw/medical_noshow.csv`):** Public Kaggle [Medical Appointment No-Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (`110,527` real appointments across `1,722+` sessions), used to validate temporal generalization and real human attendance noise (including an `Advance-Only` `lead >= 1d` evaluation excluding same-day walk-ins).

## Technologies, Frameworks & Libraries
- **Languages:** Python 3.12, HTML5, CSS3, Vanilla JavaScript (ES6), SVG
- **ML & Statistics:** `scikit-learn`, `xgboost`, `lightgbm`, `scipy`, `numpy`, `pandas`, `shap`
- **Visualization & Reproducibility:** `matplotlib`, `seaborn`, Jupyter (`nbformat`, `nbconvert`), `pytest`, GitHub Actions

## AI Disclosure (Required by iWISE Guidelines)
AI coding assistants were utilized during development for modular Python scaffolding, HTML/SVG dashboard UI implementation, and documentation formatting. All problem design, data auditing, leakage-prevention verification, metric trade-off interpretation, limitation analysis, and live code defense are understood and owned by the team.
