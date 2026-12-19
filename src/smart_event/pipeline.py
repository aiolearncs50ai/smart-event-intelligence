"""End-to-end pipeline orchestration for training, evaluation, and capacity planning."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from smart_event.analysis.eda import run_eda
from smart_event.capacity.planner import CapacityPlanConfig, build_event_capacity_forecasts
from smart_event.data.adapters import (
    download_medical_noshow_csv,
    load_any_events_for_inference,
    load_educational_events_as_canonical,
    load_medical_noshow_as_canonical,
)
from smart_event.data.generator import generate_clean_educational_events
from smart_event.data.schema import validate_canonical_df
from smart_event.evaluation.event_eval import (
    compare_capacity_policies,
    evaluate_event_forecasts,
    plot_event_forecasts,
)
from smart_event.evaluation.metrics import (
    evaluate_individual_predictions,
    plot_calibration_curve,
    plot_roc_pr_curves,
    plot_shap_summary,
)
from smart_event.features.engineering import FeatureBuilder
from smart_event.features.splits import intra_event_registration_split, temporal_event_split
from smart_event.models.train import load_artifact, save_artifact, train_and_select_models
from smart_event.reports.html_dashboard import build_standalone_html_dashboard
from smart_event.reports.summary_reports import build_final_reports


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_full_pipeline(
    df: pd.DataFrame,
    cfg: dict,
    dataset_tag: str = "educational",
    split_mode: str = "temporal_events",
) -> dict[str, object]:
    """Execute complete ML + Capacity Management pipeline on a canonical DataFrame."""
    df = validate_canonical_df(df, require_target=True)
    seed = int(cfg.get("seed", 42))

    reports_dir = Path(cfg["artifacts"]["reports_dir"]) / dataset_tag
    figures_dir = reports_dir / "figures"
    models_dir = Path(cfg["artifacts"]["models_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. EDA
    eda_summary = run_eda(df, figures_dir)

    # 2. Temporal / Registration Split
    split_cfg = cfg["splits"]
    if split_mode == "temporal_events":
        splits = temporal_event_split(
            df,
            train_frac=float(split_cfg["train_event_frac"]),
            val_frac=float(split_cfg["val_event_frac"]),
        )
    else:
        splits = intra_event_registration_split(
            df,
            train_frac=float(split_cfg["train_event_frac"]),
            val_frac=float(split_cfg["val_event_frac"]),
            seed=seed,
        )

    # 3. Leakage-Free Causal Feature Engineering
    fb = FeatureBuilder(bayesian_prior_weight=float(cfg["features"]["bayesian_prior_weight"]))
    train_ids = set(splits.train["registration_id"])
    full_feat_df = fb.build_dataframe_features(
        df, train_mask=df["registration_id"].isin(train_ids).to_numpy()
    )

    val_ids = set(splits.val["registration_id"])
    test_ids = set(splits.test["registration_id"])

    train_feat = full_feat_df[full_feat_df["registration_id"].isin(train_ids)].reset_index(drop=True)
    val_feat = full_feat_df[full_feat_df["registration_id"].isin(val_ids)].reset_index(drop=True)
    test_feat = full_feat_df[full_feat_df["registration_id"].isin(test_ids)].reset_index(drop=True)

    # 4. Train Models & Calibrate Probabilities
    mod_cfg = cfg["modeling"]
    artifact = train_and_select_models(
        train_feat_df=train_feat,
        val_feat_df=val_feat,
        feature_builder=fb,
        model_names=list(mod_cfg["models"]),
        calibration_method=str(mod_cfg["calibration_method"]),
        threshold_metric=str(mod_cfg["threshold_metric"]),
        seed=seed,
    )

    model_path = save_artifact(artifact, models_dir / f"{dataset_tag}_best_model.joblib")

    # 5. Evaluate Individual Predictions on Unseen Test Set
    X_test = artifact.feature_builder.transform(test_feat)
    y_test = test_feat["attended"].to_numpy(dtype=int)
    raw_test_probs = artifact.estimator.predict_proba(X_test)[:, 1]
    cal_test_probs = artifact.calibrator.transform(raw_test_probs)

    indiv_metrics = evaluate_individual_predictions(
        y_test, cal_test_probs, threshold=artifact.optimal_threshold
    )

    test_predictions_df = test_feat.copy()
    test_predictions_df["raw_prob"] = np.round(raw_test_probs, 5)
    test_predictions_df["pred_prob"] = np.round(cal_test_probs, 5)
    test_predictions_df["pred_attended"] = (cal_test_probs >= artifact.optimal_threshold).astype(int)
    test_predictions_df["predicted_status"] = np.where(
        test_predictions_df["pred_attended"] == 1, "Attend", "Not Attend"
    )
    test_predictions_df["action_tier"] = np.where(
        cal_test_probs >= 0.75,
        "Committed",
        np.where(cal_test_probs >= 0.40, "Persuadable (Target Reminder)", "High Risk (Waitlist Buffer)"),
    )

    # Cold-Start vs Repeat Participant Breakdown
    cohort_breakdown: dict[str, dict[str, float]] = {}
    cold_mask = test_feat["is_first_time_participant"].to_numpy() == 1.0
    for cohort_name, mask in [("cold_start", cold_mask), ("repeat", ~cold_mask)]:
        if int(mask.sum()) >= 20 and len(np.unique(y_test[mask])) == 2:
            m_dict = evaluate_individual_predictions(
                y_test[mask], cal_test_probs[mask], threshold=artifact.optimal_threshold
            )
            m_dict["count"] = float(mask.sum())
            m_dict["actual_rate"] = float(y_test[mask].mean())
            cohort_breakdown[cohort_name] = m_dict

    # 6. Event-Level Capacity Forecasts & Uncertainty Quantification
    cap_cfg_dict = cfg["capacity"]
    cap_cfg = CapacityPlanConfig(
        overflow_cost=float(cap_cfg_dict["overflow_cost"]),
        empty_seat_cost=float(cap_cfg_dict["empty_seat_cost"]),
        underutilization_threshold=float(cap_cfg_dict["underutilization_threshold"]),
    )
    event_forecasts_df = build_event_capacity_forecasts(
        test_predictions_df,
        prob_col="pred_prob",
        overdispersion_phi=artifact.overdispersion_phi,
        cfg=cap_cfg,
    )

    event_metrics = evaluate_event_forecasts(event_forecasts_df)
    train_base_rate = float(train_feat["attended"].mean())
    policy_df = compare_capacity_policies(event_forecasts_df, train_base_rate, cfg=cap_cfg)

    # 7. Save Diagnostic Plots & Reports
    plot_calibration_curve(y_test, raw_test_probs, cal_test_probs, figures_dir / "calibration_curve.png")
    plot_roc_pr_curves(y_test, cal_test_probs, figures_dir / "roc_pr_curves.png")
    plot_event_forecasts(event_forecasts_df, figures_dir / "event_forecasts.png")
    if artifact.feature_builder.feature_names_ is not None:
        plot_shap_summary(
            artifact.estimator,
            X_test,
            artifact.feature_builder.feature_names_,
            figures_dir / "shap_summary.png",
        )

    artifact.leaderboard.to_csv(reports_dir / "model_leaderboard.csv", index=False)
    policy_df.to_csv(reports_dir / "capacity_policy_comparison.csv", index=False)
    event_forecasts_df.to_csv(reports_dir / "test_event_capacity_forecasts.csv", index=False)
    test_predictions_df.to_csv(reports_dir / "test_individual_predictions.csv", index=False)

    summary = {
        "dataset_tag": dataset_tag,
        "split_mode": splits.split_mode,
        "best_model": artifact.best_model_name,
        "calibration_method": artifact.calibrator.selected_method_,
        "overdispersion_phi": artifact.overdispersion_phi,
        "model_path": Path(model_path).as_posix(),
        "eda_summary": eda_summary,
        "individual_test_metrics": indiv_metrics,
        "cohort_breakdown": cohort_breakdown,
        "event_test_metrics": event_metrics,
    }
    with open(reports_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_primary_and_benchmark(
    config_path: str | Path = "configs/default.yaml",
    include_real_benchmark: bool = True,
) -> dict[str, object]:
    """Run pipeline on educational_events.csv and Medical No-Shows benchmark (full & advance-only)."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    primary_csv = Path(data_cfg["primary_csv"])
    if not primary_csv.exists():
        generate_clean_educational_events(
            output_path=primary_csv,
            n_events=int(data_cfg["n_events"]),
            n_participants=int(data_cfg["n_participants"]),
            seed=int(cfg["seed"]),
        )

    edu_df = load_educational_events_as_canonical(primary_csv)
    edu_summary = run_full_pipeline(edu_df, cfg, dataset_tag="educational")

    # Also evaluate intra-event unseen registrations split on primary dataset
    edu_intra_summary = run_full_pipeline(
        edu_df, cfg, dataset_tag="educational_unseen_regs", split_mode="intra_event"
    )

    results: dict[str, object] = {
        "educational_unseen_events": edu_summary,
        "educational_unseen_registrations": edu_intra_summary,
    }

    if include_real_benchmark:
        bench_csv = download_medical_noshow_csv(data_cfg["benchmark_csv"])
        med_df = load_medical_noshow_as_canonical(bench_csv, advance_only=False)
        med_summary = run_full_pipeline(med_df, cfg, dataset_tag="medical_noshow_benchmark")
        results["medical_noshow_benchmark"] = med_summary

        med_adv_df = load_medical_noshow_as_canonical(bench_csv, advance_only=True)
        med_adv_summary = run_full_pipeline(med_adv_df, cfg, dataset_tag="medical_noshow_advance_only")
        results["medical_noshow_advance_only"] = med_adv_summary

    reports_root = cfg["artifacts"]["reports_dir"]
    dash_path = build_standalone_html_dashboard(reports_root, Path(reports_root) / "dashboard.html")
    en_rep, fa_rep = build_final_reports(reports_root)
    results["deliverables"] = {
        "dashboard_html": str(dash_path),
        "report_en_html": str(en_rep),
        "report_fa_html": str(fa_rep),
    }

    return results


def score_events_dataframe(
    source: pd.DataFrame | str | Path,
    model_path: str | Path = "artifacts/models/educational_best_model.joblib",
    overflow_cost: float = 2.5,
    empty_seat_cost: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize input registrations (canonical or educational schema) and produce predictions + capacity plan."""
    artifact = load_artifact(model_path)
    df = load_any_events_for_inference(source)
    feat_df = artifact.feature_builder.build_dataframe_features(df)
    X = artifact.feature_builder.transform(feat_df)
    probs = artifact.calibrator.transform(artifact.estimator.predict_proba(X)[:, 1])

    scored = feat_df.copy()
    scored["pred_prob"] = probs
    scored["pred_attended"] = (probs >= artifact.optimal_threshold).astype(int)
    scored["predicted_status"] = scored["pred_attended"].map({1: "Attend", 0: "Not Attend"})
    scored["action_tier"] = [
        "Committed" if p >= 0.75 else ("Persuadable (Target Reminder)" if p >= 0.40 else "High Risk (Waitlist Buffer)")
        for p in probs
    ]

    cap_df = build_event_capacity_forecasts(
        scored,
        prob_col="pred_prob",
        overdispersion_phi=artifact.overdispersion_phi,
        cfg=CapacityPlanConfig(overflow_cost=overflow_cost, empty_seat_cost=empty_seat_cost),
    )
    return scored, cap_df


def build_action_playbook(scored: pd.DataFrame, cap_df: pd.DataFrame) -> dict[str, list[dict]]:
    """Build ranked waitlist promotion candidates and persuadable reminder targets per event."""
    waitlist_invitees: list[dict] = []
    reminder_targets: list[dict] = []
    for _, erow in cap_df.iterrows():
        eid = str(erow["event_id"])
        k_promote = int(erow.get("optimal_waitlist_promote", 0))
        grp = scored[scored["event_id"].astype(str) == eid]
        if k_promote > 0:
            top_wait = (
                grp[grp["registration_status"] == "waitlisted"]
                .sort_values("pred_prob", ascending=False)
                .head(k_promote)
            )
            for _, r in top_wait.iterrows():
                waitlist_invitees.append(
                    {
                        "event_id": eid,
                        "registration_id": str(r["registration_id"]),
                        "participant_id": str(r["participant_id"]),
                        "pred_prob": round(float(r["pred_prob"]), 4),
                        "action": "PROMOTE_FROM_WAITLIST",
                    }
                )
        persuadable = (
            grp[
                (grp["pred_prob"] >= 0.40)
                & (grp["pred_prob"] < 0.75)
                & (grp["reminder_acknowledged"] == 0)
            ]
            .sort_values("pred_prob", ascending=False)
            .head(25)
        )
        for _, r in persuadable.iterrows():
            reminder_targets.append(
                {
                    "event_id": eid,
                    "registration_id": str(r["registration_id"]),
                    "participant_id": str(r["participant_id"]),
                    "pred_prob": round(float(r["pred_prob"]), 4),
                    "action": "SEND_TARGETED_REMINDER",
                }
            )
    return {
        "waitlist_invitees": waitlist_invitees,
        "reminder_targets": reminder_targets,
    }
