"""Leakage-free temporal event and registration splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventSplits:
    """Container holding train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    split_mode: str


def temporal_event_split(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> EventSplits:
    """Split registrations by chronologically ordered distinct events.

    Ensures all registrations for an event stay together and test events
    occur strictly after validation and training events.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    events = (
        df[["event_id", "event_datetime"]]
        .drop_duplicates("event_id")
        .sort_values(["event_datetime", "event_id"])
        .reset_index(drop=True)
    )
    n_events = len(events)
    if n_events < 5:
        raise ValueError(f"Need at least 5 distinct events to split, got {n_events}")

    train_end = max(1, int(round(n_events * train_frac)))
    val_end = max(train_end + 1, int(round(n_events * (train_frac + val_frac))))
    val_end = min(val_end, n_events - 1)

    train_ids = set(events.iloc[:train_end]["event_id"])
    val_ids = set(events.iloc[train_end:val_end]["event_id"])
    test_ids = set(events.iloc[val_end:]["event_id"])

    return EventSplits(
        train=df[df["event_id"].isin(train_ids)].copy().reset_index(drop=True),
        val=df[df["event_id"].isin(val_ids)].copy().reset_index(drop=True),
        test=df[df["event_id"].isin(test_ids)].copy().reset_index(drop=True),
        split_mode="temporal_unseen_events",
    )


def intra_event_registration_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> EventSplits:
    """Split registrations within events chronologically by registration_datetime.

    Models predicting late registrations for already-scheduled events where earlier
    signups are observed. Uses deterministic per-event ordering.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for _, group in df.groupby("event_id", sort=False):
        ordered = group.sort_values(["registration_datetime", "registration_id"])
        idx = ordered.index.to_numpy()
        n = len(idx)
        if n < 4:
            train_idx.extend(idx)
            continue
        t_end = max(1, int(round(n * train_frac)))
        v_end = min(n - 1, max(t_end + 1, int(round(n * (train_frac + val_frac)))))
        # Preserve chronological registration order within each event
        train_idx.extend(idx[:t_end])
        val_idx.extend(idx[t_end:v_end])
        test_idx.extend(idx[v_end:])

    _ = rng  # reserved if tie-breaking randomization is needed later
    return EventSplits(
        train=df.loc[train_idx].copy().reset_index(drop=True),
        val=df.loc[val_idx].copy().reset_index(drop=True),
        test=df.loc[test_idx].copy().reset_index(drop=True),
        split_mode="intra_event_unseen_registrations",
    )
