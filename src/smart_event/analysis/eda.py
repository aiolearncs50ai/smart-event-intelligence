"""Exploratory Data Analysis summary and diagnostic plots."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_eda(df: pd.DataFrame, figures_dir: str | Path) -> dict[str, object]:
    """Generate core EDA charts and summary statistics for the event dataset."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_plot = df.copy()
    df_plot["event_datetime"] = pd.to_datetime(df_plot["event_datetime"])
    df_plot["registration_datetime"] = pd.to_datetime(df_plot["registration_datetime"])
    df_plot["lead_days"] = (
        (df_plot["event_datetime"] - df_plot["registration_datetime"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)

    # 1. Attendance rate by event_type and registration_status
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    by_type = df_plot.groupby("event_type")["attended"].mean().sort_values(ascending=False)
    by_type.plot(kind="bar", ax=axes[0], color="#457b9d")
    axes[0].set_title("Attendance Rate by Event Type")
    axes[0].set_ylabel("Attendance Rate")
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis="y", alpha=0.25)

    by_status = df_plot.groupby("registration_status")["attended"].mean().sort_values(ascending=False)
    by_status.plot(kind="bar", ax=axes[1], color="#2a9d8f")
    axes[1].set_title("Attendance Rate by Registration Status")
    axes[1].set_ylabel("Attendance Rate")
    axes[1].set_ylim(0, 1)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "eda_attendance_drivers.png", dpi=160)
    plt.close(fig)

    # 2. Event-level registration vs actual attendance dispersion
    evt_agg = df_plot.groupby("event_id").agg(
        capacity=("capacity", "first"),
        registered=("registration_id", "count"),
        actual=("attended", "sum"),
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.scatter(evt_agg["registered"], evt_agg["actual"], alpha=0.65, color="#e76f51", edgecolor="white")
    max_v = max(evt_agg["registered"].max(), evt_agg["actual"].max()) * 1.05
    ax.plot([0, max_v], [0, max_v], "k--", alpha=0.6, label="100% Attendance")
    ax.set_xlabel("Registered Participants")
    ax.set_ylabel("Actual Attendees")
    ax.set_title("Registered vs. Actual Attendance Across Events")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_registered_vs_actual.png", dpi=160)
    plt.close(fig)

    return {
        "n_registrations": int(len(df_plot)),
        "n_events": int(df_plot["event_id"].nunique()),
        "n_participants": int(df_plot["participant_id"].nunique()),
        "overall_attendance_rate": float(df_plot["attended"].mean()),
        "mean_event_capacity": float(evt_agg["capacity"].mean()),
        "mean_event_registrations": float(evt_agg["registered"].mean()),
        "mean_event_actual_attendees": float(evt_agg["actual"].mean()),
    }
