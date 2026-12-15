"""Command-line interface for Smart Event Intelligence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from smart_event.capacity.planner import CapacityPlanConfig, build_event_capacity_forecasts
from smart_event.data.adapters import download_medical_noshow_csv, load_medical_noshow_as_canonical
from smart_event.data.generator import GeneratorConfig, generate_educational_events_dataset
from smart_event.data.schema import validate_canonical_df
from smart_event.models.train import load_artifact
from smart_event.pipeline import load_config, run_full_pipeline, run_primary_and_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smart Event Intelligence — Attendance Prediction & Capacity Management"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("run-all", help="Generate dataset, train models, evaluate, and benchmark.")
    p_all.add_argument("--config", default="configs/default.yaml")
    p_all.add_argument("--skip-real-benchmark", action="store_true")

    p_gen = sub.add_parser("generate-data", help="Generate educational events CSV dataset.")
    p_gen.add_argument("--config", default="configs/default.yaml")

    p_real = sub.add_parser("benchmark-real", help="Run cross-domain benchmark on Medical No-Shows CSV.")
    p_real.add_argument("--config", default="configs/default.yaml")

    p_pred = sub.add_parser("predict-csv", help="Score registrations CSV with saved model artifact.")
    p_pred.add_argument("--input-csv", required=True)
    p_pred.add_argument("--model-path", default="artifacts/models/educational_best_model.joblib")
    p_pred.add_argument("--output-dir", default="reports/inference")
    p_pred.add_argument("--overflow-cost", type=float, default=2.5)
    p_pred.add_argument("--empty-seat-cost", type=float, default=1.0)

    args = parser.parse_args()

    if args.command == "run-all":
        res = run_primary_and_benchmark(
            config_path=args.config,
            include_real_benchmark=not args.skip_real_benchmark,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "generate-data":
        cfg = load_config(args.config)
        d = cfg["data"]
        df = generate_educational_events_dataset(
            GeneratorConfig(
                seed=int(cfg["seed"]),
                n_events=int(d["n_events"]),
                n_participants=int(d["n_participants"]),
                start_date=str(d["start_date"]),
                end_date=str(d["end_date"]),
            ),
            output_path=d["primary_csv"],
        )
        print(f"Generated {len(df)} registrations across {df['event_id'].nunique()} events -> {d['primary_csv']}")
    elif args.command == "benchmark-real":
        cfg = load_config(args.config)
        bench_csv = download_medical_noshow_csv(cfg["data"]["benchmark_csv"])
        med_df = load_medical_noshow_as_canonical(bench_csv)
        res = run_full_pipeline(med_df, cfg, dataset_tag="medical_noshow_benchmark")
        print(json.dumps(res, indent=2))
    elif args.command == "predict-csv":
        artifact = load_artifact(args.model_path)
        raw_df = pd.read_csv(args.input_csv)
        has_target = "attended" in raw_df.columns
        df = validate_canonical_df(raw_df, require_target=has_target)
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
            cfg=CapacityPlanConfig(
                overflow_cost=args.overflow_cost,
                empty_seat_cost=args.empty_seat_cost,
            ),
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        scored.to_csv(out_dir / "participant_predictions.csv", index=False)
        cap_df.to_csv(out_dir / "event_capacity_recommendations.csv", index=False)
        print(f"Saved inference outputs to {out_dir}")


if __name__ == "__main__":
    main()
