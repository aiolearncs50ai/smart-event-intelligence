"""Build a standalone, offline-safe, responsive interactive HTML dashboard with Live Predictor."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from smart_event.features.engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from smart_event.models.train import load_artifact


def _export_live_scorer(model_path: str | Path) -> dict | None:
    """Export exact LogisticRegression + StandardScaler + OneHotEncoder + Calibrator weights for JS."""
    p = Path(model_path)
    if not p.exists():
        return None
    art = load_artifact(p)
    if not hasattr(art.estimator, "coef_"):
        return None

    pre = art.feature_builder.preprocessor
    num_pipe = pre.named_transformers_["num"]
    cat_pipe = pre.named_transformers_["cat"]

    scaler = num_pipe.named_steps["scaler"]
    imputer = num_pipe.named_steps["imputer"]
    ohe = cat_pipe.named_steps["ohe"]

    cal_info: dict[str, object] = {"method": art.calibrator.selected_method_}
    if art.calibrator.selected_method_ == "isotonic" and art.calibrator._isotonic is not None:
        iso = art.calibrator._isotonic
        cal_info["x"] = [round(float(v), 6) for v in iso.X_thresholds_]
        cal_info["y"] = [round(float(v), 6) for v in iso.y_thresholds_]
    elif art.calibrator.selected_method_ == "sigmoid" and art.calibrator._platt is not None:
        pl = art.calibrator._platt
        cal_info["coef"] = float(pl.coef_[0][0])
        cal_info["intercept"] = float(pl.intercept_[0])

    return {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "num_medians": [round(float(v), 6) for v in imputer.statistics_],
        "num_means": [round(float(v), 6) for v in scaler.mean_],
        "num_scales": [round(float(v), 6) for v in scaler.scale_],
        "cat_categories": [[str(c) for c in cats] for cats in ohe.categories_],
        "coef": [round(float(v), 6) for v in art.estimator.coef_[0]],
        "intercept": round(float(art.estimator.intercept_[0]), 6),
        "threshold": round(float(art.optimal_threshold), 4),
        "global_prior_rate": round(float(art.feature_builder.global_prior_rate), 4),
        "bayesian_prior_weight": float(art.feature_builder.bayesian_prior_weight),
        "calibrator": cal_info,
    }


def _load_track_payload(reports_dir: Path, tag: str, label: str) -> dict | None:
    base = reports_dir / tag
    summary_file = base / "metrics_summary.json"
    if not summary_file.exists():
        return None

    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)

    events_df = pd.read_csv(base / "test_event_capacity_forecasts.csv")
    indiv_df = pd.read_csv(base / "test_individual_predictions.csv")
    leaderboard_df = pd.read_csv(base / "model_leaderboard.csv")
    policy_df = pd.read_csv(base / "capacity_policy_comparison.csv")

    if len(events_df) > 60:
        events_df = events_df.head(60)
    keep_ids = set(events_df["event_id"])
    indiv_sub = indiv_df[indiv_df["event_id"].isin(keep_ids)]

    events_payload = []
    for _, erow in events_df.iterrows():
        eid = str(erow["event_id"])
        grp = indiv_sub[indiv_sub["event_id"] == eid]
        regs = []
        for _, r in grp.head(200).iterrows():
            p_val = float(r["pred_prob"])
            tier = str(r["action_tier"]) if "action_tier" in r else (
                "Committed" if p_val >= 0.75 else ("Persuadable (Target Reminder)" if p_val >= 0.40 else "High Risk (Waitlist Buffer)")
            )
            regs.append(
                {
                    "id": str(r["registration_id"]),
                    "pid": str(r["participant_id"]),
                    "status": str(r["registration_status"]),
                    "lead_d": round(float(r["lead_time_hours"]) / 24.0, 1),
                    "prior": f"{float(r['bayesian_prior_attendance_rate']) * 100:.0f}%",
                    "ack": "Yes" if int(r["reminder_acknowledged"]) == 1 else "No",
                    "p": round(p_val, 4),
                    "pred": str(r["predicted_status"]) if "predicted_status" in r else ("Attend" if int(r["pred_attended"]) == 1 else "Not Attend"),
                    "tier": tier,
                    "actual": ("Attend" if int(r["attended"]) == 1 else "Not Attend") if "attended" in r else "-",
                }
            )
        probs_list = [round(float(x), 4) for x in grp["pred_prob"].tolist()]
        events_payload.append(
            {
                "event_id": eid,
                "title": str(erow["event_title"]),
                "capacity": int(erow["capacity"]),
                "total_regs": int(erow["total_registrations"]),
                "waitlisted": int(erow["waitlisted_registrations"]),
                "expected": round(float(erow["expected_attendees"]), 1),
                "ci80": f"{int(erow['ci_80_low'])}-{int(erow['ci_80_high'])}",
                "overflow_p": round(float(erow["overflow_probability"]) * 100, 1),
                "actual": int(erow["actual_attendees"]) if "actual_attendees" in erow else None,
                "opt_promote": int(erow["optimal_waitlist_promote"]),
                "rec_code": str(erow["recommendation_code"]),
                "rec_text": str(erow["recommendation_text"]),
                "probs": probs_list,
                "wait_flags": [1 if s == "waitlisted" else 0 for s in grp["registration_status"].tolist()],
                "unack_flags": [1 if int(a) == 0 else 0 for a in grp["reminder_acknowledged"].tolist()],
                "regs": regs,
            }
        )

    lb_clean = pd.DataFrame(
        {
            "Model": leaderboard_df["model"].astype(str),
            "Calibration": leaderboard_df["calibration"].astype(str),
            "ROC-AUC": leaderboard_df["val_roc_auc"].map(lambda x: f"{x:.3f}"),
            "Brier": leaderboard_df["val_brier_cal"].map(lambda x: f"{x:.4f}"),
            "ECE": leaderboard_df["val_ece_cal"].map(lambda x: f"{x:.4f}"),
            "Bal. Acc": leaderboard_df["val_balanced_acc"].map(lambda x: f"{x:.3f}") if "val_balanced_acc" in leaderboard_df else "-",
            "MCC": leaderboard_df["val_mcc"].map(lambda x: f"{x:.3f}") if "val_mcc" in leaderboard_df else "-",
            "F1": leaderboard_df["val_f1_opt"].map(lambda x: f"{x:.3f}"),
        }
    )

    pol_clean = pd.DataFrame(
        {
            "Policy": policy_df["policy"].astype(str),
            "Avg Shortfall": policy_df["mean_shortfall_people"].map(lambda x: f"{x:.2f}"),
            "Avg Waste": policy_df["mean_wasted_seats"].map(lambda x: f"{x:.2f}"),
            "Overflow Rate": policy_df["overflow_event_rate"].map(lambda x: f"{x:.0%}"),
            "Avg Cost": policy_df["mean_operational_cost"].map(lambda x: f"{x:.2f}"),
            "Total Cost": policy_df["total_operational_cost"].map(lambda x: f"{x:.1f}"),
        }
    )

    cb_rows = []
    cb = summary.get("cohort_breakdown", {})
    for key, lbl in [("cold_start", "First-Time (Cold-Start)"), ("repeat", "Repeat Participants")]:
        if key in cb:
            m = cb[key]
            cb_rows.append(
                {
                    "Cohort": lbl,
                    "Count": int(m["count"]),
                    "Actual Rate": f"{m['actual_rate']:.1%}",
                    "ROC-AUC": f"{m['roc_auc']:.3f}",
                    "Bal. Acc": f"{m.get('balanced_accuracy', 0.5):.3f}",
                    "MCC": f"{m.get('mcc', 0.0):.3f}",
                    "ECE": f"{m['ece']:.4f}",
                }
            )

    live_scorer = _export_live_scorer(summary.get("model_path", ""))

    return {
        "tag": tag,
        "label": label,
        "summary": summary,
        "leaderboard": lb_clean.to_dict(orient="records"),
        "policy": pol_clean.to_dict(orient="records"),
        "cohorts": cb_rows,
        "live_scorer": live_scorer,
        "events": events_payload,
    }


def build_standalone_html_dashboard(
    reports_dir: str | Path = "reports",
    output_path: str | Path = "reports/dashboard.html",
) -> Path:
    """Bundle model results, event forecasts, Action Tiers, and Live Tester into one HTML file."""
    rdir = Path(reports_dir)
    track_defs = [
        ("educational", "Educational Events (Simulated) — Unseen Future Events"),
        ("educational_unseen_regs", "Educational Events (Simulated) — Unseen Registrations"),
        ("medical_noshow_benchmark", "Medical No-Show (Real-World Kaggle) — All Sessions"),
        ("medical_noshow_advance_only", "Medical No-Show (Real-World Kaggle) — Advance Only (lead >= 1d)"),
    ]
    tracks = []
    for tag, label in track_defs:
        payload = _load_track_payload(rdir, tag, label)
        if payload is not None:
            tracks.append(payload)

    if not tracks:
        raise RuntimeError(f"No evaluation tracks found under {rdir}")

    data_json = json.dumps(tracks)
    sample_csv_file = rdir.parent / "data" / "sample_upcoming_event.csv"
    if not sample_csv_file.exists():
        sample_csv_file = Path("data/sample_upcoming_event.csv")
    demo_csv_json = json.dumps(
        sample_csv_file.read_text(encoding="utf-8") if sample_csv_file.exists() else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Event Intelligence — Interactive Capacity Dashboard</title>
<style>
  :root {{
    --bg:#f1f5f9; --card:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#64748b;
    --primary:#2563eb; --primary-soft:#eff6ff; --danger:#dc2626; --ok:#059669; --warn:#d97706;
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow-x: hidden; }}
  .shell {{ max-width: 1240px; margin: 0 auto; padding: 20px 20px 36px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px; background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 18px 22px; border-radius: 14px; margin-bottom: 16px; box-shadow: 0 6px 18px rgba(15,23,42,0.12); }}
  .topbar h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
  .topbar .sub {{ font-size: 12.5px; color: #cbd5e1; margin-top: 3px; }}
  .track-box {{ min-width: 280px; max-width: 100%; }}
  .track-box label {{ color: #cbd5e1; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; display: block; margin-bottom: 4px; }}
  select, input[type=number], input[type=text] {{ width: 100%; padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; background: #fff; color: var(--text); }}
  input[type=range] {{ width: 100%; accent-color: var(--primary); cursor: pointer; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .tier-row {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
  @media (max-width: 960px) {{ .kpi-row, .tier-row {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .kpi-label {{ font-size: 11.5px; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 19px; font-weight: 700; margin-top: 4px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab-btn {{ border: 1px solid var(--border); background: var(--card); color: var(--muted); padding: 9px 15px; border-radius: 9px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s; }}
  .tab-btn:hover, .action-btn:hover {{ border-color: var(--primary); color: var(--primary); }}
  .tab-btn.active {{ background: var(--primary); border-color: var(--primary); color: #fff; box-shadow: 0 2px 8px rgba(37,99,235,0.25); }}
  .action-btn {{ border: 1px solid var(--border); background: var(--card); color: var(--text); padding: 9px 15px; border-radius: 9px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; font-weight: 700; }}
  .controls {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 14px; align-items: end; margin-bottom: 14px; }}
  .live-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }}
  @media (max-width: 1020px) {{ .controls {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 720px) {{ .controls, .live-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .ctrl-label {{ font-size: 12px; font-weight: 600; color: var(--muted); display: block; margin-bottom: 5px; }}
  .rec-banner {{ padding: 11px 14px; border-radius: 9px; background: var(--primary-soft); border: 1px solid #bfdbfe; font-size: 13px; margin-bottom: 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.02em; }}
  .badge-ok {{ background: #d1fae5; color: #065f46; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-danger {{ background: #fee2e2; color: #991b1b; }}
  .badge-info {{ background: #dbeafe; color: #1e40af; }}
  .chart-wrap {{ width: 100%; border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #fff; position: relative; }}
  .chart-svg {{ width: 100%; height: 320px; display: block; }}
  .tooltip {{ position: absolute; pointer-events: none; background: rgba(15,23,42,0.92); color: #fff; padding: 6px 10px; border-radius: 6px; font-size: 12px; display: none; z-index: 10; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.6px; table-layout: auto; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 8px 9px; text-align: left; word-break: break-word; }}
  th {{ background: #f8fafc; font-weight: 700; color: var(--muted); position: sticky; top: 0; z-index: 1; }}
  tr.clickable:hover {{ background: #eff6ff; cursor: pointer; }}
  .scroll-y {{ max-height: 430px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }}
  .two-col {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: minmax(0, 1fr); }} }}
  .filter-bar {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; align-items: center; }}
  .filter-bar > * {{ flex: 1 1 180px; }}
  .pbar {{ display: inline-flex; align-items: center; gap: 6px; min-width: 105px; }}
  .pbar-track {{ flex: 1; height: 7px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }}
  .pbar-fill {{ height: 100%; border-radius: 99px; }}
  .live-result {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; align-items: center; }}
  @media (max-width: 760px) {{ .live-result {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .explain-box {{ margin-top: 14px; background: #fff; border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; }}
  .explain-head {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
  .explain-head h3 {{ margin: 0; font-size: 13.5px; color: var(--text); }}
  .explain-head span {{ font-size: 11.5px; color: var(--muted); }}
  .explain-cols {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
  @media (max-width: 760px) {{ .explain-cols {{ grid-template-columns: minmax(0, 1fr); }} }}
  .exp-col-title {{ font-size: 12px; font-weight: 700; margin-bottom: 8px; }}
  .exp-row {{ display: grid; grid-template-columns: minmax(0, 1fr) 90px 58px; gap: 8px; align-items: center; margin-bottom: 7px; font-size: 12px; }}
  .exp-lbl {{ color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .exp-track {{ height: 8px; background: #f1f5f9; border-radius: 99px; overflow: hidden; }}
  .exp-fill {{ height: 100%; border-radius: 99px; }}
  .exp-val {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 700; font-size: 11.5px; }}
  @media (max-width: 640px) {{
    .shell {{ padding: 12px 10px 28px; }}
    .topbar {{ padding: 14px 14px; border-radius: 12px; }}
    .topbar h1 {{ font-size: 17px; }}
    .track-box {{ min-width: 0; width: 100%; }}
    .tabs {{ gap: 6px; }}
    .tab-btn, .action-btn {{ flex: 1 1 auto; padding: 8px 10px; font-size: 12px; text-align: center; }}
    .card {{ padding: 14px 12px; }}
    .controls, .live-grid, .kpi-row, .tier-row, .live-result {{ grid-template-columns: minmax(0, 1fr); gap: 10px; }}
    .chart-svg {{ height: 240px; }}
    #leaderTable, #policyTable, #cohortTable, #batchEventWrap table {{ display: block; width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    .exp-row {{ grid-template-columns: minmax(0, 1fr) 64px 48px; gap: 6px; }}
    .filter-bar > * {{ flex: 1 1 100%; width: 100%; }}
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div>
      <h1>Smart Event Intelligence — Capacity &amp; Attendance Dashboard</h1>
      <div class="sub">Challenge 20 | Calibrated Probabilities, Action Tiers, Cold-Start Diagnostics &amp; Live Model Tester</div>
    </div>
    <div class="track-box">
      <label for="trackSelect">Evaluation Track</label>
      <select id="trackSelect"></select>
    </div>
  </div>

  <div class="kpi-row" id="trackKpis"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-sim">Capacity Simulator</button>
    <button class="tab-btn" data-tab="tab-events">Unseen Events Overview</button>
    <button class="tab-btn" data-tab="tab-regs">Action Tiers &amp; Participants</button>
    <button class="tab-btn" data-tab="tab-live">Live Tester &amp; CSV Upload</button>
    <button class="tab-btn" data-tab="tab-bench">Benchmarks &amp; Limitations</button>
  </div>

  <div id="tab-sim" class="tab-pane active">
    <div class="card">
      <h2>Interactive What-If Event Capacity Simulator</h2>
      <div class="controls">
        <div>
          <span class="ctrl-label">Select Unseen Event</span>
          <select id="eventSelect"></select>
        </div>
        <div>
          <span class="ctrl-label">Venue Capacity (C)</span>
          <input type="number" id="capInput" min="5" max="2000" step="1">
        </div>
        <div>
          <span class="ctrl-label">Waitlist Promotions: <strong id="promVal">0</strong></span>
          <input type="range" id="promSlider" min="0" max="20" value="0">
        </div>
        <div>
          <span class="ctrl-label">Reminder Lift: <strong id="liftVal">0</strong> pp</span>
          <input type="range" id="liftSlider" min="0" max="15" value="0">
        </div>
        <div>
          <span class="ctrl-label">Overflow Penalty: <strong id="costVal">2.5</strong>x</span>
          <input type="range" id="costSlider" min="1.0" max="6.0" step="0.5" value="2.5">
        </div>
        <div>
          <span class="ctrl-label">Seat / Catering Cost ($)</span>
          <input type="number" id="unitCostInput" min="1" max="500" step="1" value="15">
        </div>
      </div>

      <div class="kpi-row" id="simKpis"></div>
      <div class="rec-banner" id="recBanner"></div>
      <div class="chart-wrap">
        <div class="tooltip" id="chartTip"></div>
        <svg id="pmfSvg" class="chart-svg" viewBox="0 0 960 320" preserveAspectRatio="none"></svg>
      </div>
    </div>
  </div>

  <div id="tab-events" class="tab-pane">
    <div class="card">
      <h2>Unseen Test Events — Capacity Forecasts &amp; Recommendations (Click any row to simulate)</h2>
      <div class="scroll-y"><table id="eventsTable"></table></div>
    </div>
  </div>

  <div id="tab-regs" class="tab-pane">
    <div class="card">
      <h2>Actionable Participant Tiers (<span id="regEvtLabel"></span>)</h2>
      <div class="tier-row" id="tierSummary"></div>
      <div class="filter-bar">
        <input type="text" id="regSearch" placeholder="Search participant ID or registration ID...">
        <select id="regStatusFilter">
          <option value="ALL">All Tiers &amp; Statuses</option>
          <option value="Committed">Tier: Committed (p &gt;= 75%)</option>
          <option value="Persuadable">Tier: Persuadable — Target Reminder (40-75%)</option>
          <option value="High Risk">Tier: High Risk — Waitlist Buffer (&lt; 40%)</option>
          <option value="waitlisted">Reg Status: Waitlisted Only</option>
        </select>
      </div>
      <div class="scroll-y"><table id="regTable"></table></div>
    </div>
  </div>

  <div id="tab-live" class="tab-pane">
    <div class="card">
      <h2>Live Single-Participant Tester (Runs Exact Trained Model Weights in Browser)</h2>
      <div id="liveNotice" style="font-size:12.5px; color:#475569; margin-bottom:14px;"></div>
      <div class="live-grid">
        <div><span class="ctrl-label">Event Type</span><select id="ltEventType"><option value="workshop">Workshop</option><option value="bootcamp">Bootcamp</option><option value="seminar">Seminar</option><option value="webinar">Webinar</option><option value="summit">Summit</option></select></div>
        <div><span class="ctrl-label">Delivery Mode</span><select id="ltFormat"><option value="in_person">In-Person</option><option value="hybrid">Hybrid</option><option value="online">Virtual / Online</option></select></div>
        <div><span class="ctrl-label">Registration Status</span><select id="ltRegStatus"><option value="confirmed">Confirmed</option><option value="early_bird">Early-Bird</option><option value="pending_approval">Pending</option><option value="waitlisted">Waitlisted</option></select></div>
        <div><span class="ctrl-label">Calendar Invite Status</span><select id="ltCalStatus"><option value="accepted">Accepted</option><option value="tentative">Tentative</option><option value="no response">No Response</option><option value="declined">Declined</option></select></div>
        <div><span class="ctrl-label">Lead Time (Days Before Event)</span><input type="number" id="ltLeadDays" value="7" min="0" max="120"></div>
        <div><span class="ctrl-label">Paid Ticket?</span><select id="ltPaid"><option value="1">Paid Ticket</option><option value="0">Free Event</option></select></div>
        <div><span class="ctrl-label">Ticket Price ($)</span><input type="number" id="ltPrice" value="99" min="0" max="500"></div>
        <div><span class="ctrl-label">Reminder Open Rate (0..1)</span><input type="number" id="ltOpenRate" value="0.67" min="0" max="1" step="0.1"></div>
        <div><span class="ctrl-label">Prior Registrations Count</span><input type="number" id="ltPriorRegs" value="3" min="0" max="50"></div>
        <div><span class="ctrl-label">Prior Attended Count</span><input type="number" id="ltPriorAtt" value="2" min="0" max="50"></div>
        <div><span class="ctrl-label">Venue Capacity</span><input type="number" id="ltCap" value="45" min="10" max="500"></div>
        <div><span class="ctrl-label">City Tier</span><select id="ltCity"><option value="local">Local</option><option value="regional">Regional</option><option value="remote">Remote</option></select></div>
      </div>
      <div class="live-result" id="liveResult"></div>
      <div class="explain-box" id="liveExplain"></div>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <h2 style="margin:0;">Batch Event CSV Uploader &amp; Actionable Outreach Playbook</h2>
        <span id="apiModeBadge" class="badge badge-info">Offline / Static JS Engine</span>
      </div>
      <p style="font-size:13px; color:#475569; margin:0 0 12px;">
        Upload an upcoming event CSV (educational or canonical schema, no <code>attended</code> column required) or click <strong>Run Demo on EVT-121</strong>. When served via <code>cli.py serve</code>, requests automatically route to <code>POST /api/predict</code>; otherwise the calibrated browser engine computes exact predictions, Promote-K recommendations, and outreach lists offline.
      </p>
      <div class="filter-bar" style="align-items:center;">
        <input type="file" id="csvUpload" accept=".csv" style="border:1px solid var(--border); padding:7px; border-radius:8px; background:#f8fafc;">
        <button type="button" id="btnDemoEvt121" class="action-btn" style="flex:0 0 auto; background:#2563eb; color:#fff; border-color:#2563eb;">Run Demo on EVT-121</button>
        <button type="button" id="btnSampleCsv" class="action-btn" style="flex:0 0 auto;">Download Sample CSV</button>
        <button type="button" id="btnDownloadScored" class="action-btn" style="flex:0 0 auto; display:none; background:#059669; color:#fff; border-color:#059669;">Download Scored CSV</button>
        <button type="button" id="btnDownloadPlaybook" class="action-btn" style="flex:0 0 auto; display:none; background:#0f172a; color:#fff; border-color:#0f172a;">Download Action Playbook</button>
      </div>
      <div id="batchStatus" style="font-size:13px; margin:8px 0;"></div>
      <div id="batchEventWrap" style="margin-bottom:14px;"></div>
      <div id="batchPlaybookWrap" class="two-col" style="display:none; margin-bottom:14px;"></div>
      <div class="scroll-y" id="batchRegWrap" style="display:none;"><table id="batchRegTable"></table></div>
    </div>
  </div>

  <div id="tab-bench" class="tab-pane">
    <div class="card" id="provenanceCard" style="background:#f8fafc;"></div>
    <div class="two-col">
      <div class="card">
        <h2>Validation Model Leaderboard</h2>
        <table id="leaderTable"></table>
      </div>
      <div class="card">
        <h2>Capacity Policy Cost Benchmark</h2>
        <table id="policyTable"></table>
      </div>
    </div>
    <div class="card">
      <h2>Cold-Start (First-Time) vs. Repeat Participant Breakdown</h2>
      <table id="cohortTable"></table>
    </div>
    <div class="card">
      <h2>Methodological Notes &amp; Honest Limitations</h2>
      <ul style="font-size:13px; color:#475569; margin:6px 0 0; padding-left:18px; line-height:1.7;">
        <li><strong>Simulated vs. Real Data Separation:</strong> <code>educational_events.csv</code> is a domain-faithful simulated dataset (150 events); real-world human behavioral validation is provided exclusively by the public Kaggle <code>medical_noshow.csv</code> dataset (110,527 rows).</li>
        <li><strong>Fair Baseline Comparison:</strong> Operational cost savings are benchmarked primarily against the <em>Static Historical Rate</em> policy (~41% lower cost on educational events, ~35% lower on real medical sessions), rather than an unrealistic 100%-attendance baseline.</li>
        <li><strong>Intra-Event Queue Shift (<code>unseen_regs</code>):</strong> In intra-event evaluation, the final 20% tail contains many waitlisted signups, causing higher ECE (~0.13) and lower interval coverage (65%/83%), where <code>Mean Only</code> slightly outperforms buffered provisioning on mean cost at the expense of higher overflow rate.</li>
        <li><strong>Pre-Event Operational Cutoff:</strong> Engagement features (<code>reminder_emails_opened</code>, <code>calendar_invite_status</code>) reflect a T-24h/T-48h pre-event decision snapshot; the <code>Advance-Only (lead &gt;= 1d)</code> track demonstrates pure pre-event behavior without same-day walk-ins.</li>
        <li><strong>Overdispersion Bound:</strong> Empirical validation dispersion <code>phi</code> is clipped to <code>[1.0, 6.0]</code> for numerical stability; correlated shocks in the simulated educational events reach the 6.0 bound.</li>
      </ul>
    </div>
  </div>
</div>

<script>
const TRACKS = {data_json};
const DEMO_EVT121_CSV = {demo_csv_json};
let apiServerReady = false;

function erf(x) {{
  const a1=0.254829592, a2=-0.284496736, a3=1.421413741, a4=-1.453152027, a5=1.061405429, p=0.3275911;
  const sign = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1.0 / (1.0 + p * x);
  const y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t*Math.exp(-x*x);
  return sign * y;
}}
function normCdf(x, mu, sigma) {{ return 0.5 * (1.0 + erf((x - mu) / (sigma * Math.SQRT2))); }}

function poissonBinomialPmf(probs) {{
  const m = probs.length;
  if (m === 0) return [1.0];
  if (m > 1200) {{
    let mu = 0, v = 0;
    for (let i = 0; i < m; i++) {{ mu += probs[i]; v += probs[i]*(1 - probs[i]); }}
    const sig = Math.sqrt(Math.max(1e-6, v));
    const pmf = new Array(m + 1); let s = 0;
    for (let k = 0; k <= m; k++) {{ pmf[k] = Math.max(0, normCdf(k + 0.5, mu, sig) - normCdf(k - 0.5, mu, sig)); s += pmf[k]; }}
    for (let k = 0; k <= m; k++) pmf[k] /= s;
    return pmf;
  }}
  const dp = new Float64Array(m + 1); dp[0] = 1.0;
  for (let i = 0; i < m; i++) {{
    const p = Math.min(1, Math.max(0, probs[i]));
    for (let k = i + 1; k >= 1; k--) dp[k] = dp[k]*(1 - p) + dp[k - 1]*p;
    dp[0] *= (1 - p);
  }}
  return Array.from(dp);
}}

function overdispersedPmf(probs, phi) {{
  const pb = poissonBinomialPmf(probs);
  const m = probs.length;
  if (m === 0 || phi <= 1.02) return pb;
  let varPb = 0; for (let i = 0; i < m; i++) varPb += probs[i]*(1 - probs[i]);
  const extraVar = Math.max(0, (phi - 1.0)*varPb);
  if (extraVar <= 1e-4) return pb;
  const extraStd = Math.sqrt(extraVar);
  const hw = Math.min(m, Math.max(3, Math.ceil(4.0*extraStd)));
  const kernel = []; let kSum = 0;
  for (let o = -hw; o <= hw; o++) {{ const w = normCdf(o + 0.5, 0, extraStd) - normCdf(o - 0.5, 0, extraStd); kernel.push(w); kSum += w; }}
  for (let i = 0; i < kernel.length; i++) kernel[i] /= kSum;
  const conv = new Array(pb.length + kernel.length - 1).fill(0);
  for (let i = 0; i < pb.length; i++) for (let j = 0; j < kernel.length; j++) conv[i + j] += pb[i]*kernel[j];
  const pmf = conv.slice(hw, hw + m + 1);
  for (let i = 0; i < hw; i++) pmf[0] += conv[i];
  for (let i = hw + m + 1; i < conv.length; i++) pmf[m] += conv[i];
  const s = pmf.reduce((a, b) => a + b, 0);
  return pmf.map(v => v / s);
}}

function badgeForRec(code) {{
  if (code === "PREPARE_OVERFLOW") return "badge-danger";
  if (code === "DOWNSIZE_VENUE") return "badge-warn";
  if (code === "INVITE_FROM_WAITLIST") return "badge-info";
  return "badge-ok";
}}

function badgeForTier(tier) {{
  if (tier.startsWith("Committed")) return "badge-ok";
  if (tier.startsWith("Persuadable")) return "badge-warn";
  return "badge-danger";
}}

function renderSimpleTable(el, rows) {{
  if (!rows || !rows.length) {{ el.innerHTML = "<tbody><tr><td>No breakdown available for this track.</td></tr></tbody>"; return; }}
  const keys = Object.keys(rows[0]);
  let h = "<thead><tr>" + keys.map(k => `<th>${{k}}</th>`).join("") + "</tr></thead><tbody>";
  for (const r of rows) h += "<tr>" + keys.map(k => `<td>${{r[k] ?? ""}}</td>`).join("") + "</tr>";
  el.innerHTML = h + "</tbody>";
}}

function drawSvgChart(pmf, cap, expN, lo80, hi80) {{
  const svg = document.getElementById("pmfSvg");
  const tip = document.getElementById("chartTip");
  const W = 960, H = 320, padL = 54, padR = 24, padT = 32, padB = 40;
  const minK = Math.max(0, Math.floor(lo80 - 16));
  const maxK = Math.min(pmf.length - 1, Math.ceil(Math.max(hi80, cap) + 16));
  const span = Math.max(1, maxK - minK + 1);
  let maxP = 0.001;
  for (let k = minK; k <= maxK; k++) if (pmf[k] > maxP) maxP = pmf[k];

  const plotW = W - padL - padR, plotH = H - padT - padB;
  const barW = Math.max(2, (plotW / span) * 0.78);
  const xPos = k => padL + ((k - minK + 0.5) / span) * plotW;
  const yPos = p => padT + plotH * (1 - p / (maxP * 1.12));

  let s = `<rect x="0" y="0" width="${{W}}" height="${{H}}" fill="#ffffff"/>`;
  const xLo = xPos(lo80) - barW/2, xHi = xPos(hi80) + barW/2;
  s += `<rect x="${{xLo.toFixed(1)}}" y="${{padT}}" width="${{Math.max(4, xHi - xLo).toFixed(1)}}" height="${{plotH}}" fill="#dbeafe" opacity="0.45"/>`;

  for (let g = 0; g <= 4; g++) {{
    const pVal = (maxP * 1.12) * (g / 4);
    const y = yPos(pVal);
    s += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="#e2e8f0" stroke-width="1"/>`;
    s += `<text x="${{padL - 8}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" font-size="11" fill="#64748b">${{(pVal*100).toFixed(1)}}%</text>`;
  }}

  for (let k = minK; k <= maxK; k++) {{
    const cx = xPos(k), y = yPos(pmf[k]), h = Math.max(1, padT + plotH - y);
    const fill = k > cap ? "#ef4444" : "#3b82f6";
    s += `<rect class="pmf-bar" data-k="${{k}}" data-p="${{(pmf[k]*100).toFixed(2)}}" x="${{(cx - barW/2).toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{h.toFixed(1)}}" rx="2" fill="${{fill}}" opacity="0.88"/>`;
  }}

  const step = Math.max(1, Math.ceil(span / 12));
  for (let k = minK; k <= maxK; k += step) s += `<text x="${{xPos(k).toFixed(1)}}" y="${{H - 14}}" text-anchor="middle" font-size="11" fill="#64748b">${{k}}</text>`;
  s += `<text x="${{W/2}}" y="${{H - 2}}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569">Predicted Attendees (k)</text>`;

  if (expN >= minK && expN <= maxK) {{
    const xe = xPos(expN);
    s += `<line x1="${{xe.toFixed(1)}}" y1="${{padT}}" x2="${{xe.toFixed(1)}}" y2="${{padT+plotH}}" stroke="#059669" stroke-width="2.2" stroke-dasharray="4,4"/>`;
    s += `<text x="${{xe.toFixed(1)}}" y="${{padT - 8}}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#059669">Expected=${{expN.toFixed(1)}}</text>`;
  }}
  if (cap >= minK && cap <= maxK) {{
    const xc = xPos(cap);
    s += `<line x1="${{xc.toFixed(1)}}" y1="${{padT}}" x2="${{xc.toFixed(1)}}" y2="${{padT+plotH}}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="7,4"/>`;
    s += `<text x="${{xc.toFixed(1)}}" y="${{padT + 14}}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#dc2626">Capacity=${{cap}}</text>`;
  }}

  svg.innerHTML = s;
  svg.querySelectorAll(".pmf-bar").forEach(b => {{
    b.addEventListener("mousemove", e => {{
      const rect = svg.parentElement.getBoundingClientRect();
      tip.style.display = "block";
      tip.style.left = Math.min(rect.width - 140, Math.max(8, e.clientX - rect.left + 10)) + "px";
      tip.style.top = Math.max(8, e.clientY - rect.top - 36) + "px";
      tip.textContent = `Attendees: ${{b.dataset.k}} | Prob: ${{b.dataset.p}}%`;
    }});
    b.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
  }});
}}

let curTrackIdx = 0, curEvtIdx = 0;

function renderRegTable() {{
  const evt = TRACKS[curTrackIdx].events[curEvtIdx];
  document.getElementById("regEvtLabel").textContent = `${{evt.event_id}} — ${{evt.title}}`;
  const cComm = evt.regs.filter(r => r.tier.startsWith("Committed")).length;
  const cPers = evt.regs.filter(r => r.tier.startsWith("Persuadable")).length;
  const cRisk = evt.regs.filter(r => r.tier.startsWith("High Risk")).length;
  document.getElementById("tierSummary").innerHTML = `
    <div class="kpi"><div class="kpi-label">Committed (p &gt;= 75%)</div><div class="kpi-val" style="color:#059669">${{cComm}}</div></div>
    <div class="kpi"><div class="kpi-label">Persuadable — Target Reminder (40-75%)</div><div class="kpi-val" style="color:#d97706">${{cPers}}</div></div>
    <div class="kpi"><div class="kpi-label">High Risk — Waitlist Buffer (&lt; 40%)</div><div class="kpi-val" style="color:#dc2626">${{cRisk}}</div></div>
  `;

  const q = (document.getElementById("regSearch").value || "").toLowerCase();
  const st = document.getElementById("regStatusFilter").value;
  const rows = evt.regs.filter(r => {{
    if (q && !r.id.toLowerCase().includes(q) && !r.pid.toLowerCase().includes(q)) return false;
    if (st === "Committed" && !r.tier.startsWith("Committed")) return false;
    if (st === "Persuadable" && !r.tier.startsWith("Persuadable")) return false;
    if (st === "High Risk" && !r.tier.startsWith("High Risk")) return false;
    if (st === "waitlisted" && r.status !== "waitlisted") return false;
    return true;
  }});

  let h = "<thead><tr><th>Reg ID</th><th>Participant</th><th>Status</th><th>Lead (d)</th><th>Prior</th><th>Probability</th><th>Predicted</th><th>Action Tier</th><th>Actual</th></tr></thead><tbody>";
  for (const r of rows) {{
    const pct = (r.p * 100).toFixed(1);
    const col = r.p >= 0.75 ? "#059669" : (r.p >= 0.40 ? "#d97706" : "#dc2626");
    const pBadge = r.pred === "Attend" ? "badge-ok" : "badge-danger";
    h += `<tr>
      <td>${{r.id}}</td><td>${{r.pid}}</td><td>${{r.status}}</td><td>${{r.lead_d}}</td><td>${{r.prior}}</td>
      <td><div class="pbar"><span>${{pct}}%</span><div class="pbar-track"><div class="pbar-fill" style="width:${{pct}}%;background:${{col}}"></div></div></div></td>
      <td><span class="badge ${{pBadge}}">${{r.pred}}</span></td>
      <td><span class="badge ${{badgeForTier(r.tier)}}">${{r.tier}}</span></td>
      <td>${{r.actual}}</td>
    </tr>`;
  }}
  document.getElementById("regTable").innerHTML = h + "</tbody>";
}}

function interpIsotonic(xVal, xs, ys) {{
  if (!xs || !xs.length) return xVal;
  if (xVal <= xs[0]) return ys[0];
  if (xVal >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i++) {{
    if (xVal >= xs[i] && xVal <= xs[i + 1]) {{
      const span = xs[i + 1] - xs[i];
      if (span <= 1e-12) return ys[i];
      return ys[i] + ((xVal - xs[i]) / span) * (ys[i + 1] - ys[i]);
    }}
  }}
  return xVal;
}}

function scoreSingle(scorer, numMap, catMap) {{
  let z = scorer.intercept;
  let wIdx = 0;
  scorer.numeric_features.forEach((fname, i) => {{
    const raw = numMap[fname] ?? scorer.num_medians[i];
    const scaled = (raw - scorer.num_means[i]) / (scorer.num_scales[i] || 1.0);
    z += scaled * scorer.coef[wIdx++];
  }});
  scorer.categorical_features.forEach((cname, i) => {{
    const val = catMap[cname] || "";
    scorer.cat_categories[i].forEach(cat => {{
      if (val === cat) z += scorer.coef[wIdx];
      wIdx++;
    }});
  }});

  const rawP = 1.0 / (1.0 + Math.exp(-Math.min(20, Math.max(-20, z))));
  let calP = rawP;
  if (scorer.calibrator.method === "isotonic") {{
    calP = interpIsotonic(rawP, scorer.calibrator.x, scorer.calibrator.y);
  }} else if (scorer.calibrator.method === "sigmoid") {{
    const logit = Math.log(Math.min(1-1e-6, Math.max(1e-6, rawP)) / (1 - Math.min(1-1e-6, Math.max(1e-6, rawP))));
    calP = 1.0 / (1.0 + Math.exp(-(scorer.calibrator.coef * logit + scorer.calibrator.intercept)));
  }}
  return Math.min(0.999, Math.max(0.001, calP));
}}

function explainSingle(scorer, numMap, catMap, leadD, price, priorRegs, priorAtt, openRate, cap) {{
  const contribs = {{}};
  let wIdx = 0;
  scorer.numeric_features.forEach((fname, i) => {{
    const raw = numMap[fname] ?? scorer.num_medians[i];
    const scaled = (raw - scorer.num_means[i]) / (scorer.num_scales[i] || 1.0);
    contribs[fname] = scaled * scorer.coef[wIdx++];
  }});
  scorer.categorical_features.forEach((cname, i) => {{
    const cats = scorer.cat_categories[i];
    const ws = cats.map(() => scorer.coef[wIdx++]);
    const meanW = ws.length ? ws.reduce((a, b) => a + b, 0) / ws.length : 0;
    const val = catMap[cname] || "";
    const hit = cats.indexOf(val);
    if (hit >= 0) contribs["cat:" + cname] = ws[hit] - meanW;
  }});

  const items = [
    {{ label: `Calendar: ${{catMap.calendar_invite_status}}`, v: contribs["cat:calendar_invite_status"] || 0 }},
    {{ label: `Reg Status: ${{catMap.registration_status}}`, v: contribs["cat:registration_status"] || 0 }},
    {{ label: `Event Type: ${{catMap.event_type}}`, v: contribs["cat:event_type"] || 0 }},
    {{ label: `Format: ${{catMap.format}}`, v: contribs["cat:format"] || 0 }},
    {{ label: `City Tier: ${{catMap.city_tier}}`, v: contribs["cat:city_tier"] || 0 }},
    {{ label: `Reminder Open Rate (${{(openRate*100).toFixed(0)}}%)`, v: (contribs["reminder_open_rate"] || 0) + (contribs["reminder_acknowledged"] || 0) + (contribs["reminder_sent"] || 0) }},
    {{ label: `Paid / Price ($${{price}})`, v: (contribs["is_paid"] || 0) + (contribs["ticket_price"] || 0) }},
    {{ label: `Lead Time (${{leadD}}d)`, v: (contribs["lead_time_hours"] || 0) + (contribs["log_lead_time_hours"] || 0) }},
    {{ label: `Prior Attended (${{priorAtt}}/${{priorRegs}})`, v: contribs["prior_attended_count"] || 0 }},
    {{ label: `Prior No-Shows (${{Math.max(0, priorRegs - priorAtt)}})`, v: contribs["prior_no_show_count"] || 0 }},
    {{ label: `Venue Capacity (${{cap}})`, v: contribs["capacity"] || 0 }},
  ].filter(d => Math.abs(d.v) >= 0.015);

  const pos = items.filter(d => d.v > 0).sort((a, b) => b.v - a.v).slice(0, 3);
  const neg = items.filter(d => d.v < 0).sort((a, b) => a.v - b.v).slice(0, 3);
  const maxAbs = Math.max(0.25, ...pos.map(d => d.v), ...neg.map(d => Math.abs(d.v)));

  const renderCol = (rows, color, emptyMsg) => rows.length
    ? rows.map(r => {{
        const w = Math.min(100, (Math.abs(r.v) / maxAbs) * 100).toFixed(0);
        const sign = r.v >= 0 ? "+" : "";
        return `<div class="exp-row"><span class="exp-lbl" title="${{r.label}}">${{r.label}}</span><div class="exp-track"><div class="exp-fill" style="width:${{w}}%;background:${{color}};"></div></div><span class="exp-val" style="color:${{color}};">${{sign}}${{r.v.toFixed(2)}}</span></div>`;
      }}).join("")
    : `<div style="font-size:12px;color:var(--muted);">${{emptyMsg}}</div>`;

  return `
    <div class="explain-head">
      <h3>Local Feature Explanation (Why This Prediction?)</h3>
      <span>Log-odds contribution vs. training average (pre-Isotonic calibration)</span>
    </div>
    <div class="explain-cols">
      <div>
        <div class="exp-col-title" style="color:#059669;">Top Factors Increasing Attendance</div>
        ${{renderCol(pos, "#059669", "No strong positive drivers above baseline.")}}
      </div>
      <div>
        <div class="exp-col-title" style="color:#dc2626;">Top Factors Decreasing Attendance</div>
        ${{renderCol(neg, "#dc2626", "No strong risk factors below baseline.")}}
      </div>
    </div>
  `;
}}

function runLiveTest() {{
  const scorer = TRACKS[curTrackIdx].live_scorer;
  const noticeEl = document.getElementById("liveNotice");
  const resEl = document.getElementById("liveResult");
  const expEl = document.getElementById("liveExplain");
  if (!scorer) {{
    noticeEl.textContent = "Live browser scoring is available for LogisticRegression tracks.";
    resEl.innerHTML = "";
    expEl.innerHTML = "";
    return;
  }}
  noticeEl.textContent = `Scoring with exact trained weights from track: ${{TRACKS[curTrackIdx].label}} (Calibrator: ${{scorer.calibrator.method}})`;

  const leadD = Math.max(0, parseFloat(document.getElementById("ltLeadDays").value) || 0);
  const leadH = leadD * 24.0;
  const isPaid = parseInt(document.getElementById("ltPaid").value) || 0;
  const price = isPaid ? (parseFloat(document.getElementById("ltPrice").value) || 0) : 0;
  const openRate = Math.min(1, Math.max(0, parseFloat(document.getElementById("ltOpenRate").value) || 0));
  const priorRegs = Math.max(0, parseInt(document.getElementById("ltPriorRegs").value) || 0);
  const priorAtt = Math.min(priorRegs, Math.max(0, parseInt(document.getElementById("ltPriorAtt").value) || 0));
  const cap = Math.max(5, parseInt(document.getElementById("ltCap").value) || 45);
  const calStat = document.getElementById("ltCalStatus").value;
  const ack = (openRate > 0 || calStat === "accepted") ? 1 : 0;
  const bayesRate = (priorAtt + scorer.bayesian_prior_weight * scorer.global_prior_rate) / (priorRegs + scorer.bayesian_prior_weight);

  const numMap = {{
    lead_time_hours: leadH,
    log_lead_time_hours: Math.log1p(leadH),
    registered_hour: 14, registered_dow: 2, event_hour: 10, event_dow: 3,
    is_weekend: 0, is_evening: 0, is_early_morning: 0, duration_hours: 3,
    capacity: cap, is_paid: isPaid, ticket_price: price,
    reminder_sent: leadD >= 1 ? 1 : 0, reminder_acknowledged: ack, reminder_open_rate: openRate,
    event_total_registrations: cap, event_fill_ratio: 1.0, event_confirmed_ratio: 0.9,
    event_waitlisted_ratio: 0.05, registration_order_pct: 0.5, is_overbooked_signup: 0,
    prior_registrations_count: priorRegs, prior_attended_count: priorAtt,
    prior_no_show_count: Math.max(0, priorRegs - priorAtt),
    bayesian_prior_attendance_rate: bayesRate,
    is_first_time_participant: priorRegs === 0 ? 1 : 0,
    last_event_attended: priorRegs === 0 ? -1 : (priorAtt > 0 ? 1 : 0),
    days_since_last_registration: priorRegs === 0 ? -1 : 21,
  }};

  const catMap = {{
    event_type: document.getElementById("ltEventType").value,
    format: document.getElementById("ltFormat").value,
    topic_category: "Applied GenAI",
    role_segment: "professional",
    city_tier: document.getElementById("ltCity").value,
    registration_status: document.getElementById("ltRegStatus").value,
    calendar_invite_status: calStat,
    channel: "email",
  }};

  const calP = scoreSingle(scorer, numMap, catMap);
  const status = calP >= scorer.threshold ? "Attend" : "Not Attend";
  const tier = calP >= 0.75 ? "Committed" : (calP >= 0.40 ? "Persuadable (Target Reminder)" : "High Risk (Waitlist Buffer)");
  const statusBadge = status === "Attend" ? "badge-ok" : "badge-danger";

  resEl.innerHTML = `
    <div><div class="kpi-label">Calibrated Attendance Prob</div><div class="kpi-val">${{(calP*100).toFixed(1)}}%</div></div>
    <div><div class="kpi-label">Predicted Status (thr=${{scorer.threshold}})</div><div style="margin-top:6px;"><span class="badge ${{statusBadge}}" style="font-size:13px;">${{status}}</span></div></div>
    <div><div class="kpi-label">Recommended Action Tier</div><div style="margin-top:6px;"><span class="badge ${{badgeForTier(tier)}}" style="font-size:12px;">${{tier}}</span></div></div>
    <div><div class="kpi-label">Causal Prior Rate (Smoothed)</div><div class="kpi-val">${{(bayesRate*100).toFixed(1)}}%</div></div>
  `;
  expEl.innerHTML = explainSingle(scorer, numMap, catMap, leadD, price, priorRegs, priorAtt, openRate, cap);
}}

function parseCsvText(text) {{
  const lines = text.trim().split(/\\r?\\n/).filter(l => l.trim().length > 0);
  if (lines.length < 2) return [];
  const parseLine = line => {{
    const out = []; let cur = "", inQ = false;
    for (let i = 0; i < line.length; i++) {{
      const ch = line[i];
      if (ch === '"') {{ inQ = !inQ; }}
      else if (ch === ',' && !inQ) {{ out.push(cur.trim()); cur = ""; }}
      else {{ cur += ch; }}
    }}
    out.push(cur.trim());
    return out;
  }};
  const headers = parseLine(lines[0]);
  return lines.slice(1).map(l => {{
    const vals = parseLine(l);
    const obj = {{}};
    headers.forEach((h, i) => obj[h] = vals[i] ?? "");
    return obj;
  }});
}}

let lastScoredCsv = "";
let lastPlaybookCsv = "";

function evalCostFromPmf(pmf, capacity, overflowCost, emptyCost) {{
  let expEmpty = 0, expOver = 0, pOver = 0;
  for (let k = 0; k < pmf.length; k++) {{
    expEmpty += pmf[k] * Math.max(0, capacity - k);
    expOver += pmf[k] * Math.max(0, k - capacity);
    if (k > capacity) pOver += pmf[k];
  }}
  return {{
    expCost: emptyCost * expEmpty + overflowCost * expOver,
    pOverflow: pOver,
  }};
}}

function renderBatchOutputs(evtSummaries, scoredRows, playbook, engineLabel) {{
  const statusEl = document.getElementById("batchStatus");
  const evtWrap = document.getElementById("batchEventWrap");
  const pbWrap = document.getElementById("batchPlaybookWrap");
  const regWrap = document.getElementById("batchRegWrap");
  const dlBtn = document.getElementById("btnDownloadScored");
  const dlPbBtn = document.getElementById("btnDownloadPlaybook");

  statusEl.innerHTML = `<span class="badge badge-ok">Scored ${{scoredRows.length}} registrations across ${{evtSummaries.length}} event(s)</span> <span class="badge badge-info">${{engineLabel}}</span>`;
  let eh = "<table><thead><tr><th>Event ID</th><th>Capacity</th><th>Regs</th><th>Expected</th><th>80% Band</th><th>Overflow Risk</th><th>Promote Waitlist</th><th>Rec. Catering</th><th>Recommendation</th></tr></thead><tbody>";
  evtSummaries.forEach(e => {{
    eh += `<tr><td><strong>${{e.event_id}}</strong></td><td>${{e.capacity}}</td><td>${{e.total_registrations}}</td><td>${{Number(e.expected_attendees).toFixed(1)}}</td><td>${{e.ci_80_low}}-${{e.ci_80_high}}</td><td>${{(Number(e.overflow_probability)*100).toFixed(1)}}%</td><td><strong>${{e.optimal_waitlist_promote ?? 0}}</strong></td><td>${{e.recommended_catering_count ?? "-"}}</td><td><span class="badge ${{badgeForRec(e.recommendation_code)}}">${{e.recommendation_code}}</span></td></tr>`;
  }});
  evtWrap.innerHTML = eh + "</tbody></table>";

  const inv = (playbook && playbook.waitlist_invitees) ? playbook.waitlist_invitees : [];
  const rem = (playbook && playbook.reminder_targets) ? playbook.reminder_targets : [];
  let invHtml = inv.length
    ? "<table><thead><tr><th>Event</th><th>Reg ID</th><th>Participant</th><th>Odds</th></tr></thead><tbody>" +
      inv.slice(0, 30).map(x => `<tr><td>${{x.event_id}}</td><td><code>${{x.registration_id}}</code></td><td>${{x.participant_id}}</td><td><strong>${{(Number(x.pred_prob)*100).toFixed(1)}}%</strong></td></tr>`).join("") +
      "</tbody></table>"
    : `<p style="font-size:12.5px;color:var(--muted);margin:6px 0;">No safe waitlist promotions recommended.</p>`;
  let remHtml = rem.length
    ? "<table><thead><tr><th>Event</th><th>Reg ID</th><th>Participant</th><th>Odds</th></tr></thead><tbody>" +
      rem.slice(0, 30).map(x => `<tr><td>${{x.event_id}}</td><td><code>${{x.registration_id}}</code></td><td>${{x.participant_id}}</td><td><strong>${{(Number(x.pred_prob)*100).toFixed(1)}}%</strong></td></tr>`).join("") +
      "</tbody></table>"
    : `<p style="font-size:12.5px;color:var(--muted);margin:6px 0;">No unacknowledged persuadable registrants found.</p>`;

  pbWrap.innerHTML = `
    <div style="border:1px solid var(--border);border-radius:10px;padding:12px 14px;background:#f0fdf4;">
      <div style="font-weight:700;font-size:13px;color:#065f46;margin-bottom:6px;">Waitlist Invitees Playbook (${{inv.length}} recommended)</div>
      <div class="scroll-y" style="max-height:210px;background:#fff;">${{invHtml}}</div>
    </div>
    <div style="border:1px solid var(--border);border-radius:10px;padding:12px 14px;background:#fffbeb;">
      <div style="font-weight:700;font-size:13px;color:#92400e;margin-bottom:6px;">Persuadable Reminder Targets (${{rem.length}} unacknowledged, 40–75%)</div>
      <div class="scroll-y" style="max-height:210px;background:#fff;">${{remHtml}}</div>
    </div>
  `;
  pbWrap.style.display = "grid";

  let rh = "<thead><tr><th>Reg ID</th><th>Event</th><th>Participant</th><th>Status</th><th>Prob</th><th>Predicted</th><th>Action Tier</th></tr></thead><tbody>";
  scoredRows.slice(0, 200).forEach(r => {{
    const pBadge = r.predicted_status === "Attend" ? "badge-ok" : "badge-danger";
    rh += `<tr><td>${{r.registration_id}}</td><td>${{r.event_id}}</td><td>${{r.participant_id}}</td><td>${{r.registration_status}}</td><td>${{(Number(r.pred_prob)*100).toFixed(1)}}%</td><td><span class="badge ${{pBadge}}">${{r.predicted_status}}</span></td><td><span class="badge ${{badgeForTier(r.action_tier)}}">${{r.action_tier}}</span></td></tr>`;
  }});
  document.getElementById("batchRegTable").innerHTML = rh + "</tbody>";
  regWrap.style.display = "block";

  lastScoredCsv = "registration_id,event_id,participant_id,registration_status,pred_prob,predicted_status,action_tier\\n" +
    scoredRows.map(r => `${{r.registration_id}},${{r.event_id}},${{r.participant_id}},${{r.registration_status}},${{Number(r.pred_prob).toFixed(4)}},${{r.predicted_status}},"${{r.action_tier}}"`).join("\\n");
  const allPb = inv.concat(rem);
  lastPlaybookCsv = "event_id,registration_id,participant_id,pred_prob,action\\n" +
    allPb.map(x => `${{x.event_id}},${{x.registration_id}},${{x.participant_id}},${{Number(x.pred_prob).toFixed(4)}},${{x.action}}`).join("\\n");
  dlBtn.style.display = "inline-block";
  dlPbBtn.style.display = allPb.length ? "inline-block" : "none";
}}

function scoreBatchInBrowser(rows) {{
  const scorer = TRACKS[0].live_scorer || TRACKS[curTrackIdx].live_scorer;
  const statusEl = document.getElementById("batchStatus");
  if (!scorer) {{
    statusEl.innerHTML = `<span class="badge badge-danger">No linear scorer loaded.</span>`;
    return;
  }}
  const isCanon = ("format" in rows[0]) && ("capacity" in rows[0]);
  const reqCols = isCanon
    ? ["registration_id","event_id","event_type","format","capacity","registration_status"]
    : ["registration_id","event_id","event_type","delivery_mode","event_capacity","registration_status"];
  const missing = reqCols.filter(c => !(c in rows[0]));
  if (missing.length) {{
    statusEl.innerHTML = `<span class="badge badge-danger">Missing required schema columns: ${{missing.join(", ")}}</span>`;
    document.getElementById("batchEventWrap").innerHTML = "";
    document.getElementById("batchPlaybookWrap").style.display = "none";
    document.getElementById("batchRegWrap").style.display = "none";
    document.getElementById("btnDownloadScored").style.display = "none";
    document.getElementById("btnDownloadPlaybook").style.display = "none";
    return;
  }}

  const modeMap = {{"In-Person":"in_person","Virtual":"online","Hybrid":"hybrid"}};
  const statMap = {{"Confirmed":"confirmed","Early-Bird":"early_bird","Waitlisted":"waitlisted","Pending":"pending_approval","Cancelled":"waitlisted"}};
  const byEvt = {{}};
  rows.forEach(r => {{
    byEvt[r.event_id] = byEvt[r.event_id] || [];
    byEvt[r.event_id].push(r);
  }});

  const scoredRows = [];
  const evtSummaries = [];
  const waitlistInvitees = [];
  const reminderTargets = [];
  const phi = TRACKS[0].summary.overdispersion_phi || 1.0;

  Object.keys(byEvt).forEach(eid => {{
    const grp = byEvt[eid].slice().sort((a, b) =>
      String(a.registration_datetime || "").localeCompare(String(b.registration_datetime || "")) ||
      String(a.registration_id).localeCompare(String(b.registration_id))
    );
    const cap = Math.max(5, parseInt(grp[0].event_capacity ?? grp[0].capacity) || 40);
    const nTot = grp.length;
    const normStat = s => statMap[s] || String(s || "confirmed").toLowerCase();
    const nConf = grp.filter(r => ["confirmed","early_bird"].includes(normStat(r.registration_status))).length;
    const nWait = grp.filter(r => normStat(r.registration_status) === "waitlisted").length;
    const evtProbs = [];
    const evtScored = [];

    grp.forEach((r, idx) => {{
      const eDt = r.event_datetime ? new Date(String(r.event_datetime).replace(" ", "T")) : null;
      const rDt = r.registration_datetime ? new Date(String(r.registration_datetime).replace(" ", "T")) : null;
      const hasValidDts = eDt && !isNaN(eDt.getTime()) && rDt && !isNaN(rDt.getTime());
      const leadD = Math.max(0, hasValidDts ? ((eDt - rDt) / 86400000.0) : (parseFloat(r.lead_time_days) || 0));
      const leadH = leadD * 24.0;
      const evtHour = hasValidDts ? eDt.getHours() : 10;
      const evtDow = hasValidDts ? ((eDt.getDay() + 6) % 7) : 3;
      const regHour = hasValidDts ? rDt.getHours() : 14;
      const regDow = hasValidDts ? ((rDt.getDay() + 6) % 7) : 2;
      const isPaid = parseInt(r.is_paid) || 0;
      const price = parseFloat(r.ticket_price) || 0;
      const remSent = ("reminder_sent" in r) ? (parseFloat(r.reminder_sent) || 0) : (parseFloat(r.reminder_emails_sent) || 0);
      const remOpen = parseFloat(r.reminder_emails_opened) || 0;
      const openRate = ("reminder_open_rate" in r && r.reminder_open_rate !== "") ? (parseFloat(r.reminder_open_rate) || 0) : (remSent > 0 ? remOpen / remSent : 0);
      const calStat = (r.calendar_invite_status || "unknown").toLowerCase();
      const ack = ("reminder_acknowledged" in r) ? (parseInt(r.reminder_acknowledged) || 0) : ((remOpen > 0 || calStat === "accepted") ? 1 : 0);
      const pRegs = Math.max(0, parseInt(r.prior_registrations_count) || 0);
      const pAtt = Math.min(pRegs, Math.max(0, parseInt(r.prior_attended_count ?? r.prior_attendances_count) || 0));
      const bayes = (pAtt + scorer.bayesian_prior_weight * scorer.global_prior_rate) / (pRegs + scorer.bayesian_prior_weight);
      const daysSince = parseFloat(r.days_since_last_registration ?? r.days_since_last_interaction);
      const numMap = {{
        lead_time_hours: leadH, log_lead_time_hours: Math.log1p(leadH),
        registered_hour: regHour, registered_dow: regDow, event_hour: evtHour, event_dow: evtDow,
        is_weekend: hasValidDts ? (evtDow >= 5 ? 1 : 0) : (parseInt(r.is_weekend) || 0),
        is_evening: evtHour >= 18 ? 1 : 0, is_early_morning: evtHour <= 9 ? 1 : 0,
        duration_hours: parseFloat(r.duration_hours) || 3, capacity: cap, is_paid: isPaid, ticket_price: price,
        reminder_sent: remSent > 0 ? 1 : 0, reminder_acknowledged: ack, reminder_open_rate: openRate,
        event_total_registrations: nTot, event_fill_ratio: nTot / cap,
        event_confirmed_ratio: nConf / nTot, event_waitlisted_ratio: nWait / nTot,
        registration_order_pct: nTot > 1 ? idx / (nTot - 1) : 0,
        is_overbooked_signup: (idx + 1) > cap ? 1 : 0,
        prior_registrations_count: pRegs, prior_attended_count: pAtt,
        prior_no_show_count: Math.max(0, pRegs - pAtt), bayesian_prior_attendance_rate: bayes,
        is_first_time_participant: pRegs === 0 ? 1 : 0,
        last_event_attended: pRegs === 0 ? -1 : (pAtt > 0 ? 1 : 0),
        days_since_last_registration: pRegs === 0 ? -1 : (isNaN(daysSince) ? 21 : daysSince),
      }};
      const rawFmt = r.delivery_mode ?? r.format ?? "in_person";
      const catMap = {{
        event_type: (r.event_type || "workshop").toLowerCase(),
        format: modeMap[rawFmt] || String(rawFmt).toLowerCase(),
        topic_category: r.event_topic || r.topic_category || "Applied GenAI",
        role_segment: (r.participant_segment || r.role_segment || "professional").toLowerCase(),
        city_tier: (r.city_tier || "local").toLowerCase(),
        registration_status: normStat(r.registration_status),
        calendar_invite_status: calStat,
        channel: (r.registration_channel || r.channel || "website").toLowerCase(),
      }};
      const p = scoreSingle(scorer, numMap, catMap);
      evtProbs.push(p);
      const pred = p >= scorer.threshold ? "Attend" : "Not Attend";
      const tier = p >= 0.75 ? "Committed" : (p >= 0.40 ? "Persuadable (Target Reminder)" : "High Risk (Waitlist Buffer)");
      const rowOut = {{
        registration_id: r.registration_id, event_id: eid, participant_id: r.participant_id || "-",
        registration_status: r.registration_status, norm_status: catMap.registration_status,
        reminder_acknowledged: ack, pred_prob: p, predicted_status: pred, action_tier: tier,
      }};
      evtScored.push(rowOut);
      scoredRows.push(rowOut);
    }});

    const pmf = overdispersedPmf(evtProbs, phi);
    let expN = 0, stdVar = 0, cum = 0, lo80 = 0, hi80 = pmf.length - 1, lo95 = 0, hi95 = pmf.length - 1;
    let f80L = false, f80H = false, f95L = false, f95H = false;
    for (let k = 0; k < pmf.length; k++) expN += k * pmf[k];
    for (let k = 0; k < pmf.length; k++) {{
      stdVar += pmf[k] * Math.pow(k - expN, 2);
      cum += pmf[k];
      if (!f95L && cum >= 0.025) {{ lo95 = k; f95L = true; }}
      if (!f80L && cum >= 0.10) {{ lo80 = k; f80L = true; }}
      if (!f80H && cum >= 0.90) {{ hi80 = k; f80H = true; }}
      if (!f95H && cum >= 0.975) {{ hi95 = k; f95H = true; }}
    }}
    const stdN = Math.sqrt(Math.max(0, stdVar));
    const baseEval = evalCostFromPmf(pmf, cap, 2.5, 1.0);

    // Exact planner.py waitlist promotion optimization (cost-aware under P(overflow) <= 0.25)
    let bestPromote = 0;
    const activeProbs = evtScored.filter(x => x.norm_status !== "waitlisted").map(x => x.pred_prob);
    const waitSorted = evtScored.filter(x => x.norm_status === "waitlisted").slice().sort((a, b) => b.pred_prob - a.pred_prob);
    if (waitSorted.length > 0) {{
      const waitProbs = waitSorted.map(x => x.pred_prob);
      const liftProbs = waitProbs.map(p => Math.min(0.95, Math.max(0.05, p + 0.25)));
      let bestCost = baseEval.expCost;
      const maxK = Math.min(waitProbs.length, 60);
      for (let kProm = 1; kProm <= maxK; kProm++) {{
        const candProbs = activeProbs.concat(liftProbs.slice(0, kProm), waitProbs.slice(kProm));
        const candEval = evalCostFromPmf(overdispersedPmf(candProbs, phi), cap, 2.5, 1.0);
        if (candEval.expCost < bestCost && candEval.pOverflow <= 0.25) {{
          bestCost = candEval.expCost;
          bestPromote = kProm;
        }}
      }}
    }}

    let rec = "OPTIMAL_CAPACITY";
    if (baseEval.pOverflow >= 0.25) rec = "PREPARE_OVERFLOW";
    else if (bestPromote > 0) rec = "INVITE_FROM_WAITLIST";
    else if (hi95 < Math.floor(0.65 * cap)) rec = "DOWNSIZE_VENUE";
    const recCatering = Math.min(cap + 5, Math.max(1, Math.round(expN + 0.5 * stdN)));

    evtSummaries.push({{
      event_id: eid, capacity: cap, total_registrations: nTot, expected_attendees: expN,
      ci_80_low: lo80, ci_80_high: hi80, overflow_probability: baseEval.pOverflow,
      optimal_waitlist_promote: bestPromote, recommended_catering_count: recCatering, recommendation_code: rec,
    }});
    waitSorted.slice(0, bestPromote).forEach(x => waitlistInvitees.push({{
      event_id: eid, registration_id: x.registration_id, participant_id: x.participant_id,
      pred_prob: x.pred_prob, action: "PROMOTE_FROM_WAITLIST",
    }}));
    evtScored
      .filter(x => x.pred_prob >= 0.40 && x.pred_prob < 0.75 && x.reminder_acknowledged === 0)
      .sort((a, b) => b.pred_prob - a.pred_prob)
      .slice(0, 25)
      .forEach(x => reminderTargets.push({{
        event_id: eid, registration_id: x.registration_id, participant_id: x.participant_id,
        pred_prob: x.pred_prob, action: "SEND_TARGETED_REMINDER",
      }}));
  }});

  renderBatchOutputs(
    evtSummaries,
    scoredRows,
    {{ waitlist_invitees: waitlistInvitees, reminder_targets: reminderTargets }},
    "Offline Browser Engine"
  );
}}

async function handleBatchCsvText(text) {{
  const statusEl = document.getElementById("batchStatus");
  const rows = parseCsvText(text);
  if (!rows.length) {{
    statusEl.innerHTML = `<span class="badge badge-danger">CSV file is empty or invalid.</span>`;
    return;
  }}
  if (apiServerReady) {{
    try {{
      statusEl.innerHTML = `<span class="badge badge-info">Scoring via POST /api/predict...</span>`;
      const resp = await fetch("/api/predict", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ registrations: rows }}),
      }});
      if (resp.ok) {{
        const data = await resp.json();
        renderBatchOutputs(
          data.capacity_forecasts || [],
          data.predictions || [],
          data.playbook || {{}},
          "Live Python API (/api/predict)"
        );
        return;
      }}
    }} catch (_err) {{
      // Fall back gracefully to in-browser engine
    }}
  }}
  scoreBatchInBrowser(rows);
}}

function updateSimulation() {{
  const track = TRACKS[curTrackIdx];
  const evt = track.events[curEvtIdx];
  const cap = parseInt(document.getElementById("capInput").value) || evt.capacity;
  const promK = parseInt(document.getElementById("promSlider").value) || 0;
  const liftPp = parseInt(document.getElementById("liftSlider").value) || 0;
  const overCost = parseFloat(document.getElementById("costSlider").value) || 2.5;
  const unitCost = Math.max(1, parseFloat(document.getElementById("unitCostInput").value) || 15);
  document.getElementById("promVal").textContent = promK;
  document.getElementById("liftVal").textContent = liftPp;
  document.getElementById("costVal").textContent = overCost.toFixed(1);

  const probs = evt.probs.slice();
  if (promK > 0) {{
    const waitIdx = [];
    for (let i = 0; i < probs.length; i++) if (evt.wait_flags[i]) waitIdx.push(i);
    waitIdx.sort((a, b) => probs[b] - probs[a]);
    for (let j = 0; j < Math.min(promK, waitIdx.length); j++) {{
      const idx = waitIdx[j];
      probs[idx] = Math.min(0.95, Math.max(0.05, probs[idx] + 0.25));
    }}
  }}
  if (liftPp > 0) {{
    for (let i = 0; i < probs.length; i++) if (evt.unack_flags[i]) probs[i] = Math.min(0.99, probs[i] + liftPp / 100.0);
  }}

  const phi = track.summary.overdispersion_phi || 1.0;
  const pmf = overdispersedPmf(probs, phi);
  let expN = 0, pOverflow = 0, expCost = 0, staticExpCost = 0, cum = 0, lo80 = 0, hi80 = pmf.length - 1;
  const histRate = (track.summary.eda_summary && track.summary.eda_summary.overall_attendance_rate) || 0.64;
  const staticProvision = Math.round(evt.total_regs * histRate);
  let foundLo = false, foundHi = false;
  for (let k = 0; k < pmf.length; k++) {{
    expN += k * pmf[k]; cum += pmf[k];
    if (!foundLo && cum >= 0.10) {{ lo80 = k; foundLo = true; }}
    if (!foundHi && cum >= 0.90) {{ hi80 = k; foundHi = true; }}
    if (k > cap) pOverflow += pmf[k];
    expCost += pmf[k] * (overCost * Math.max(0, k - cap) + 1.0 * Math.max(0, cap - k));
    staticExpCost += pmf[k] * (overCost * Math.max(0, k - staticProvision) + 1.0 * Math.max(0, staticProvision - k));
  }}
  const dollarCost = expCost * unitCost;
  const dollarSaved = (staticExpCost - expCost) * unitCost;

  document.getElementById("simKpis").innerHTML = `
    <div class="kpi"><div class="kpi-label">Expected Attendees</div><div class="kpi-val">${{expN.toFixed(1)}}</div></div>
    <div class="kpi"><div class="kpi-label">80% Prediction Band</div><div class="kpi-val">${{lo80}} - ${{hi80}}</div></div>
    <div class="kpi"><div class="kpi-label">Overflow Risk P(N &gt; C)</div><div class="kpi-val" style="color:${{pOverflow>=0.25 ? '#dc2626':'#059669'}}">${{(pOverflow*100).toFixed(1)}}%</div></div>
    <div class="kpi"><div class="kpi-label">Cost / Savings vs. Static</div><div class="kpi-val">${{expCost.toFixed(1)}} (${{dollarSaved>=0?'+':'-'}}$${{Math.abs(dollarSaved).toFixed(0)}})</div></div>
    <div class="kpi"><div class="kpi-label">Actual Ground Truth</div><div class="kpi-val">${{evt.actual ?? "N/A"}}</div></div>
  `;
  document.getElementById("recBanner").innerHTML =
    `<span class="badge ${{badgeForRec(evt.rec_code)}}">${{evt.rec_code}}</span><span>${{evt.rec_text}} &nbsp;|&nbsp; <strong>Est. Budget Cost:</strong> $${{dollarCost.toFixed(0)}} (at $${{unitCost}}/seat; Static Rate: $${{(staticExpCost*unitCost).toFixed(0)}})</span>`;

  drawSvgChart(pmf, cap, expN, lo80, hi80);
  renderRegTable();
}}

function loadEvent(idx) {{
  curEvtIdx = idx;
  document.getElementById("eventSelect").value = String(idx);
  const evt = TRACKS[curTrackIdx].events[curEvtIdx];
  document.getElementById("capInput").value = evt.capacity;
  const promSlider = document.getElementById("promSlider");
  promSlider.max = Math.max(0, evt.waitlisted);
  promSlider.value = Math.min(evt.opt_promote, evt.waitlisted);
  document.getElementById("liftSlider").value = 0;
  updateSimulation();
}}

function renderEventsTable() {{
  const evts = TRACKS[curTrackIdx].events;
  let h = "<thead><tr><th>Event ID</th><th>Title</th><th>Capacity</th><th>Regs</th><th>Expected</th><th>80% Band</th><th>Actual</th><th>Overflow Risk</th><th>Action</th></tr></thead><tbody>";
  evts.forEach((e, i) => {{
    h += `<tr class="clickable" data-idx="${{i}}">
      <td><strong>${{e.event_id}}</strong></td><td>${{e.title}}</td><td>${{e.capacity}}</td><td>${{e.total_regs}}</td>
      <td>${{e.expected}}</td><td>${{e.ci80}}</td><td>${{e.actual ?? "-"}}</td><td>${{e.overflow_p}}%</td>
      <td><span class="badge ${{badgeForRec(e.rec_code)}}">${{e.rec_code}}</span></td>
    </tr>`;
  }});
  const tbl = document.getElementById("eventsTable");
  tbl.innerHTML = h + "</tbody>";
  tbl.querySelectorAll("tr.clickable").forEach(tr => {{
    tr.addEventListener("click", () => {{
      loadEvent(parseInt(tr.dataset.idx));
      document.querySelector('[data-tab="tab-sim"]').click();
    }});
  }});
}}

function loadTrack(idx) {{
  curTrackIdx = idx;
  const track = TRACKS[curTrackIdx];
  const im = track.summary.individual_test_metrics;
  const em = track.summary.event_test_metrics;
  document.getElementById("trackKpis").innerHTML = `
    <div class="kpi"><div class="kpi-label">Best Model (${{track.summary.calibration_method}})</div><div class="kpi-val">${{track.summary.best_model}}</div></div>
    <div class="kpi"><div class="kpi-label">ROC-AUC / Bal. Acc / MCC</div><div class="kpi-val">${{im.roc_auc.toFixed(3)}} / ${{(im.balanced_accuracy ?? 0.5).toFixed(2)}} / ${{(im.mcc ?? 0).toFixed(2)}}</div></div>
    <div class="kpi"><div class="kpi-label">ECE / F1 (vs All-Attend ${{(im.all_attend_f1 ?? 0).toFixed(2)}})</div><div class="kpi-val">${{im.ece.toFixed(4)}} / ${{im.f1.toFixed(3)}}</div></div>
    <div class="kpi"><div class="kpi-label">Event Headcount MAE</div><div class="kpi-val">${{em.event_mae.toFixed(2)}} ppl</div></div>
    <div class="kpi"><div class="kpi-label">80% / 95% Coverage</div><div class="kpi-val">${{(em.picp_80*100).toFixed(0)}}% / ${{(em.picp_95*100).toFixed(0)}}%</div></div>
  `;
  const isSim = track.tag.startsWith("educational");
  document.getElementById("provenanceCard").innerHTML = isSim
    ? `<span class="badge badge-info">SIMULATED BENCHMARK</span> &nbsp; <strong>Domain-Faithful Educational Dataset:</strong> 14,075 synthetic registrations across 150 events used to evaluate educational features (waitlists, calendar invites, ticket pricing). Real-world empirical proof is provided by the Kaggle Medical No-Show tracks.`
    : `<span class="badge badge-ok">REAL-WORLD DATA</span> &nbsp; <strong>Kaggle Medical Appointment No-Shows (110,527 records):</strong> Real human attendance behavior across 1,722+ sessions, used to validate temporal generalization and calibrated uncertainty.`;

  document.getElementById("eventSelect").innerHTML =
    track.events.map((e, i) => `<option value="${{i}}">${{e.event_id}} — ${{e.title}} (Cap=${{e.capacity}}, Regs=${{e.total_regs}})</option>`).join("");
  renderSimpleTable(document.getElementById("leaderTable"), track.leaderboard);
  renderSimpleTable(document.getElementById("policyTable"), track.policy);
  renderSimpleTable(document.getElementById("cohortTable"), track.cohorts);
  renderEventsTable();
  loadEvent(0);
  runLiveTest();
}}

document.querySelectorAll(".tab-btn[data-tab]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const targetPane = document.getElementById(btn.dataset.tab);
    if (!targetPane) return;
    document.querySelectorAll(".tab-btn[data-tab]").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    targetPane.classList.add("active");
  }});
}});

const trackSel = document.getElementById("trackSelect");
trackSel.innerHTML = TRACKS.map((t, i) => `<option value="${{i}}">${{t.label}}</option>`).join("");
trackSel.addEventListener("change", e => loadTrack(parseInt(e.target.value)));
document.getElementById("eventSelect").addEventListener("change", e => loadEvent(parseInt(e.target.value)));
["capInput","promSlider","liftSlider","costSlider","unitCostInput"].forEach(id =>
  document.getElementById(id).addEventListener("input", updateSimulation)
);
document.getElementById("regSearch").addEventListener("input", renderRegTable);
document.getElementById("regStatusFilter").addEventListener("change", renderRegTable);
["ltEventType","ltFormat","ltRegStatus","ltCalStatus","ltLeadDays","ltPaid","ltPrice","ltOpenRate","ltPriorRegs","ltPriorAtt","ltCap","ltCity"].forEach(id => {{
  document.getElementById(id).addEventListener("input", runLiveTest);
  document.getElementById(id).addEventListener("change", runLiveTest);
}});
document.getElementById("csvUpload").addEventListener("change", e => {{
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = ev => handleBatchCsvText(ev.target.result);
  reader.readAsText(file);
}});
function buildFallbackSampleCsv() {{
  const hdr = "registration_id,event_id,event_type,event_topic,delivery_mode,event_capacity,is_weekend,duration_hours,is_paid,ticket_price,lead_time_days,participant_id,participant_segment,city_tier,registration_channel,registration_status,prior_registrations_count,prior_attendances_count,days_since_last_interaction,reminder_emails_sent,reminder_emails_opened,calendar_invite_status";
  const rows = [];
  const statuses = ["Confirmed","Confirmed","Early-Bird","Pending","Waitlisted"];
  const cals = ["Accepted","Accepted","Tentative","No Response","Declined"];
  for (let i = 1; i <= 25; i++) {{
    const st = i > 20 ? "Waitlisted" : statuses[i % 4];
    const cal = cals[i % 5];
    const pRegs = i % 5;
    const pAtt = Math.max(0, pRegs - (i % 2));
    rows.push(`REG-DEMO-${{i}},EVT-DEMO-01,Workshop,Applied GenAI,In-Person,20,0,3.0,1,99,${{(i%14)+2}},USR-DEMO-${{i}},Professional,Local,Direct Email,${{st}},${{pRegs}},${{pAtt}},18,3,${{i%4}},${{cal}}`);
  }}
  return hdr + "\\n" + rows.join("\\n");
}}
document.getElementById("btnDemoEvt121").addEventListener("click", () => {{
  handleBatchCsvText(DEMO_EVT121_CSV || buildFallbackSampleCsv());
}});
document.getElementById("btnSampleCsv").addEventListener("click", () => {{
  const csvText = DEMO_EVT121_CSV || buildFallbackSampleCsv();
  const blob = new Blob([csvText], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sample_upcoming_event.csv";
  a.click();
}});
document.getElementById("btnDownloadScored").addEventListener("click", () => {{
  if (!lastScoredCsv) return;
  const blob = new Blob([lastScoredCsv], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "scored_event_predictions.csv";
  a.click();
}});
document.getElementById("btnDownloadPlaybook").addEventListener("click", () => {{
  if (!lastPlaybookCsv) return;
  const blob = new Blob([lastPlaybookCsv], {{ type: "text/csv" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "actionable_outreach_playbook.csv";
  a.click();
}});
if (window.location.protocol.startsWith("http")) {{
  fetch("/health").then(r => r.ok ? r.json() : null).then(d => {{
    if (d && d.status === "ok" && d.model_exists) {{
      apiServerReady = true;
      const b = document.getElementById("apiModeBadge");
      b.className = "badge badge-ok";
      b.textContent = "Live Python API Connected (/api/predict)";
    }}
  }}).catch(() => {{}});
}}
loadTrack(0);
</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
