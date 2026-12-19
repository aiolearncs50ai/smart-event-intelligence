"""Unit and integration tests verifying zero leakage, math invariants, and pipeline integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_event.capacity.planner import (
    CapacityPlanConfig,
    build_event_capacity_forecasts,
    overdispersed_attendance_pmf,
    poisson_binomial_pmf,
)
from smart_event.data.generator import GeneratorConfig, generate_educational_events_dataset
from smart_event.features.engineering import FeatureBuilder, add_causal_history_features, add_static_features
from smart_event.features.splits import temporal_event_split
from smart_event.models.calibration import ProbabilityCalibrator
from smart_event.models.train import train_and_select_models


def test_causal_history_zero_future_leakage() -> None:
    """Mutating target labels on future events must not change features of earlier events."""
    df = generate_educational_events_dataset(
        GeneratorConfig(seed=7, n_events=20, n_participants=80)
    )
    df_static = add_static_features(df)

    # Flip all attended labels in the second half of chronological events
    cutoff_dt = df_static["event_datetime"].median()
    df_mutated = df_static.copy()
    future_mask = df_mutated["event_datetime"] > cutoff_dt
    df_mutated.loc[future_mask, "attended"] = 1 - df_mutated.loc[future_mask, "attended"]

    feat_orig = add_causal_history_features(df_static, global_prior_rate=0.65)
    feat_mut = add_causal_history_features(df_mutated, global_prior_rate=0.65)

    past_orig = feat_orig[feat_orig["event_datetime"] <= cutoff_dt].reset_index(drop=True)
    past_mut = feat_mut[feat_mut["event_datetime"] <= cutoff_dt].reset_index(drop=True)

    hist_cols = [
        "prior_registrations_count",
        "prior_attended_count",
        "prior_no_show_count",
        "bayesian_prior_attendance_rate",
        "last_event_attended",
        "days_since_last_registration",
    ]
    pd.testing.assert_frame_equal(past_orig[hist_cols], past_mut[hist_cols])


def test_poisson_binomial_exact_moments() -> None:
    """Verify exact PMF normalization, expected value, and variance."""
    probs = np.array([0.1, 0.4, 0.7, 0.9, 0.55])
    pmf = poisson_binomial_pmf(probs)

    assert len(pmf) == len(probs) + 1
    assert np.isclose(pmf.sum(), 1.0, atol=1e-9)

    k = np.arange(len(pmf), dtype=float)
    mean = float(np.sum(pmf * k))
    var = float(np.sum(pmf * (k - mean) ** 2))

    expected_mean = float(probs.sum())
    expected_var = float(np.sum(probs * (1.0 - probs)))

    assert np.isclose(mean, expected_mean, atol=1e-7)
    assert np.isclose(var, expected_var, atol=1e-7)


def test_overdispersion_widens_variance() -> None:
    """Verify phi > 1.0 spreads the distribution compared to pure Poisson-Binomial."""
    probs = np.full(60, 0.65)
    pmf_base = overdispersed_attendance_pmf(probs, overdispersion_phi=1.0)
    pmf_wide = overdispersed_attendance_pmf(probs, overdispersion_phi=2.5)

    k = np.arange(len(probs) + 1, dtype=float)
    var_base = float(np.sum(pmf_base * (k - np.sum(pmf_base * k)) ** 2))
    var_wide = float(np.sum(pmf_wide * (k - np.sum(pmf_wide * k)) ** 2))

    assert np.isclose(pmf_wide.sum(), 1.0, atol=1e-9)
    assert var_wide > var_base * 1.8


def test_calibration_bounds() -> None:
    """Verify calibrator outputs valid probabilities in (0, 1)."""
    rng = np.random.default_rng(123)
    raw = rng.uniform(0.05, 0.95, size=300)
    y = (rng.random(300) < raw).astype(int)

    cal = ProbabilityCalibrator(method="auto").fit(y, raw)
    out = cal.transform(raw)
    assert np.all((out > 0.0) & (out < 1.0))


def test_end_to_end_smoke_pipeline() -> None:
    """Run full pipeline end-to-end on a compact generated dataset."""
    df = generate_educational_events_dataset(
        GeneratorConfig(seed=99, n_events=30, n_participants=250)
    )
    splits = temporal_event_split(df, train_frac=0.6, val_frac=0.2)

    fb = FeatureBuilder(bayesian_prior_weight=3.0)
    train_ids = set(splits.train["registration_id"])
    full_feat = fb.build_dataframe_features(
        df, train_mask=df["registration_id"].isin(train_ids).to_numpy()
    )
    train_f = full_feat[full_feat["registration_id"].isin(train_ids)].reset_index(drop=True)
    val_f = full_feat[full_feat["registration_id"].isin(set(splits.val["registration_id"]))].reset_index(drop=True)
    test_f = full_feat[full_feat["registration_id"].isin(set(splits.test["registration_id"]))].reset_index(drop=True)

    artifact = train_and_select_models(
        train_feat_df=train_f,
        val_feat_df=val_f,
        feature_builder=fb,
        model_names=["logistic_regression", "random_forest"],
        calibration_method="auto",
        seed=99,
    )

    X_test = artifact.feature_builder.transform(test_f)
    probs = artifact.calibrator.transform(artifact.estimator.predict_proba(X_test)[:, 1])
    test_f["pred_prob"] = probs

    evt_df = build_event_capacity_forecasts(
        test_f,
        prob_col="pred_prob",
        overdispersion_phi=artifact.overdispersion_phi,
        cfg=CapacityPlanConfig(overflow_cost=2.5, empty_seat_cost=1.0),
    )

    assert len(evt_df) == splits.test["event_id"].nunique()
    assert (evt_df["ci_95_low"] <= evt_df["expected_attendees"]).all()
    assert (evt_df["expected_attendees"] <= evt_df["ci_95_high"]).all()


def test_targetless_inference_schema_and_prediction() -> None:
    """Verify pipeline scores unseen future event CSVs that have no attended column."""
    from smart_event.data.schema import validate_canonical_df

    df = generate_educational_events_dataset(
        GeneratorConfig(seed=11, n_events=25, n_participants=180)
    )
    splits = temporal_event_split(df, train_frac=0.6, val_frac=0.2)
    fb = FeatureBuilder(bayesian_prior_weight=3.0)
    train_ids = set(splits.train["registration_id"])
    full_feat = fb.build_dataframe_features(
        df, train_mask=df["registration_id"].isin(train_ids).to_numpy()
    )
    train_f = full_feat[full_feat["registration_id"].isin(train_ids)].reset_index(drop=True)
    val_f = full_feat[full_feat["registration_id"].isin(set(splits.val["registration_id"]))].reset_index(drop=True)

    artifact = train_and_select_models(
        train_feat_df=train_f,
        val_feat_df=val_f,
        feature_builder=fb,
        model_names=["logistic_regression"],
        calibration_method="sigmoid",
        seed=11,
    )

    # Drop target column to simulate real pre-event inference input
    unseen_no_target = splits.test.drop(columns=["attended"]).copy()
    validated = validate_canonical_df(unseen_no_target, require_target=False)
    feat_unseen = artifact.feature_builder.build_dataframe_features(validated)
    X_unseen = artifact.feature_builder.transform(feat_unseen)
    probs = artifact.calibrator.transform(artifact.estimator.predict_proba(X_unseen)[:, 1])

    feat_unseen["pred_prob"] = probs
    feat_unseen["predicted_status"] = np.where(probs >= artifact.optimal_threshold, "Attend", "Not Attend")
    cap_df = build_event_capacity_forecasts(
        feat_unseen, prob_col="pred_prob", overdispersion_phi=artifact.overdispersion_phi
    )

    assert len(probs) == len(unseen_no_target)
    assert set(feat_unseen["predicted_status"]).issubset({"Attend", "Not Attend"})
    assert "actual_attendees" not in cap_df.columns
    assert (cap_df["expected_attendees"] > 0).all()


def test_educational_targetless_sample_csv_and_dashboard_schema() -> None:
    """Verify predict-csv pipeline handles both full educational CSVs and timestamp-less dashboard CSVs."""
    from pathlib import Path
    from smart_event.pipeline import build_action_playbook, score_events_dataframe

    sample_path = Path("data/sample_upcoming_event.csv")
    assert sample_path.exists(), "data/sample_upcoming_event.csv must exist for CLI and dashboard demos."

    scored, cap_df = score_events_dataframe(sample_path)
    assert len(scored) == 190
    assert len(cap_df) == 1
    assert cap_df.iloc[0]["event_id"] == "EVT-121"
    assert "actual_attendees" not in cap_df.columns
    assert (scored["prior_registrations_count"] > 0).sum() == 169
    assert 138.0 <= float(cap_df.iloc[0]["expected_attendees"]) <= 143.0
    playbook = build_action_playbook(scored, cap_df)
    assert len(playbook["waitlist_invitees"]) == int(cap_df.iloc[0]["optimal_waitlist_promote"])

    # Also test minimal timestamp-less schema exported by dashboard Download Sample Event CSV
    raw = pd.read_csv(sample_path).head(15).drop(columns=["event_datetime", "registration_datetime", "event_title"])
    scored_min, cap_min = score_events_dataframe(raw)
    assert len(scored_min) == 15
    assert len(cap_min) == 1
    assert scored_min["pred_prob"].between(0.0, 1.0).all()


def test_web_server_health_and_predict_api() -> None:
    """Verify local REST server responds to GET routes and POST /api/predict."""
    import json
    import threading
    import urllib.request
    from smart_event.web_server import create_server

    server = create_server(host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["model_exists"] is True

        for route in ["/", "/index.html", "/reports/eda/01_eda_and_data_audit.html"]:
            with urllib.request.urlopen(f"{base_url}{route}", timeout=20) as resp:
                assert resp.status == 200
                _ = resp.read()

        sample_rows = pd.read_csv("data/sample_upcoming_event.csv").head(5).to_dict(orient="records")
        req = urllib.request.Request(
            f"{base_url}/api/predict",
            data=json.dumps({"registrations": sample_rows}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        assert out["n_registrations"] == 5
        assert out["n_events"] == 1
        assert "playbook" in out
        assert len(out["predictions"]) == 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
