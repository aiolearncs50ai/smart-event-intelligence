"""Event-level headcount accuracy, interval coverage, and capacity policy benchmarks."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smart_event.capacity.planner import CapacityPlanConfig


def evaluate_event_forecasts(event_df: pd.DataFrame) -> dict[str, float]:
    """Compute event-level headcount error and Prediction Interval Coverage Probability."""
    actual = event_df["actual_attendees"].to_numpy(dtype=float)
    pred = event_df["expected_attendees"].to_numpy(dtype=float)
    err = pred - actual
    abs_err = np.abs(err)

    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(err.mean())
    mape = float(np.mean(abs_err / np.maximum(1.0, actual)) * 100.0)
    picp_80 = float(event_df["covered_80"].mean())
    picp_95 = float(event_df["covered_95"].mean())
    mean_width_80 = float((event_df["ci_80_high"] - event_df["ci_80_low"]).mean())
    mean_width_95 = float((event_df["ci_95_high"] - event_df["ci_95_low"]).mean())

    return {
        "n_events": float(len(event_df)),
        "event_mae": mae,
        "event_rmse": rmse,
        "event_mape_pct": mape,
        "event_bias": bias,
        "picp_80": picp_80,
        "picp_95": picp_95,
        "mean_width_80": mean_width_80,
        "mean_width_95": mean_width_95,
    }


def compare_capacity_policies(
    event_df: pd.DataFrame,
    train_base_rate: float,
    cfg: CapacityPlanConfig | None = None,
) -> pd.DataFrame:
    """Compare resource allocation cost across Naive, Static-Rate, and Smart Event policies.

    Simulates provisioning resources/seats for each unseen event:
      - Naive (100% Registered): provision for total_registrations
      - Static Historical Rate: provision for round(total_registrations * train_base_rate)
      - Smart Event Model: provision for recommended_catering_count (expected + risk buffer)
    """
    cfg = cfg or CapacityPlanConfig()
    actual = event_df["actual_attendees"].to_numpy(dtype=float)
    total_regs = event_df["total_registrations"].to_numpy(dtype=float)

    policies = {
        "Naive (100% Registered)": total_regs,
        f"Static Historical Rate ({train_base_rate:.0%})": np.round(total_regs * train_base_rate),
        "Smart Event Intelligence (Calibrated + Buffer)": event_df["recommended_catering_count"].to_numpy(dtype=float),
        "Smart Event Mean Only (E[N])": np.round(event_df["expected_attendees"].to_numpy(dtype=float)),
    }

    rows = []
    for name, provisioned in policies.items():
        shortfall = np.maximum(0.0, actual - provisioned)
        waste = np.maximum(0.0, provisioned - actual)
        total_cost = cfg.overflow_cost * shortfall + cfg.empty_seat_cost * waste
        rows.append(
            {
                "policy": name,
                "mean_shortfall_people": float(shortfall.mean()),
                "mean_wasted_seats": float(waste.mean()),
                "overflow_event_rate": float((actual > provisioned).mean()),
                "mean_operational_cost": float(total_cost.mean()),
                "total_operational_cost": float(total_cost.sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("mean_operational_cost").reset_index(drop=True)


def plot_event_forecasts(
    event_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot Actual vs Expected Attendees with 80% prediction bands on unseen events."""
    ordered = event_df.sort_values("expected_attendees").reset_index(drop=True)
    x = np.arange(len(ordered))
    y_true = ordered["actual_attendees"].to_numpy()
    y_pred = ordered["expected_attendees"].to_numpy()
    lo_80 = ordered["ci_80_low"].to_numpy()
    hi_80 = ordered["ci_80_high"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Left: Scatter Actual vs Predicted
    axes[0].scatter(y_pred, y_true, alpha=0.75, color="#1d3557", edgecolor="white", s=55)
    lim_max = max(float(y_true.max()), float(y_pred.max())) * 1.05
    axes[0].plot([0, lim_max], [0, lim_max], "r--", linewidth=1.5, label="Ideal (y = x)")
    axes[0].set_xlabel("Predicted Expected Attendees")
    axes[0].set_ylabel("Actual Attendees")
    axes[0].set_title("Unseen Events: Actual vs. Predicted Attendance")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Right: Ordered events with 80% uncertainty band
    axes[1].fill_between(x, lo_80, hi_80, color="#a8dadc", alpha=0.55, label="80% Prediction Interval")
    axes[1].plot(x, y_pred, color="#1d3557", linewidth=1.8, label="Expected Attendees")
    axes[1].scatter(x, y_true, color="#e63946", s=24, zorder=4, label="Actual Attendees")
    axes[1].set_xlabel("Unseen Test Events (Sorted by Predicted Size)")
    axes[1].set_ylabel("Attendees")
    axes[1].set_title(f"Event Uncertainty Coverage (80% PICP = {ordered['covered_80'].mean():.1%})")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
