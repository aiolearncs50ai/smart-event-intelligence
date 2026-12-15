"""Canonical schema definition and validation for Smart Event Intelligence."""

from __future__ import annotations

from typing import Iterable
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "registration_id",
    "event_id",
    "event_title",
    "event_type",
    "format",
    "event_datetime",
    "duration_hours",
    "capacity",
    "topic_category",
    "is_paid",
    "ticket_price",
    "participant_id",
    "role_segment",
    "city_tier",
    "registration_datetime",
    "registration_status",
    "reminder_sent",
    "reminder_acknowledged",
    "channel",
    "attended",
)

CANONICAL_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS

VALID_REGISTRATION_STATUSES = {
    "confirmed",
    "early_bird",
    "waitlisted",
    "pending_approval",
}


def validate_canonical_df(
    df: pd.DataFrame,
    require_target: bool = True,
    extra_allowed: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Validate and normalize types for a canonical registrations DataFrame.

    Returns a copy sorted chronologically by (event_datetime, registration_datetime)
    so downstream causal feature builders operate deterministically.
    """
    required = list(REQUIRED_COLUMNS)
    if not require_target:
        required = [c for c in required if c != "attended"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required canonical columns: {missing}")

    out = df.copy()
    out["event_datetime"] = pd.to_datetime(out["event_datetime"])
    out["registration_datetime"] = pd.to_datetime(out["registration_datetime"])

    if (out["capacity"] <= 0).any():
        raise ValueError("All events must have strictly positive capacity.")

    invalid_times = out["registration_datetime"] > out["event_datetime"]
    if invalid_times.any():
        # Clamp rare noisy timestamps to event_datetime after raising awareness
        raise ValueError(
            f"Found {int(invalid_times.sum())} registrations occurring after event_datetime."
        )

    numeric_cols = ["duration_hours", "capacity", "is_paid", "ticket_price", "reminder_sent", "reminder_acknowledged"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="raise")

    if require_target:
        out["attended"] = out["attended"].astype(int)
        if not set(out["attended"].unique()).issubset({0, 1}):
            raise ValueError("Target column 'attended' must contain only binary values {0, 1}.")

    out = out.sort_values(
        ["event_datetime", "event_id", "registration_datetime", "registration_id"]
    ).reset_index(drop=True)
    return out
