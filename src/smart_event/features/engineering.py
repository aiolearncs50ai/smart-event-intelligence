"""Leakage-free causal feature engineering for Smart Event Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: list[str] = [
    "lead_time_hours",
    "log_lead_time_hours",
    "registered_hour",
    "registered_dow",
    "event_hour",
    "event_dow",
    "is_weekend",
    "is_evening",
    "is_early_morning",
    "duration_hours",
    "capacity",
    "is_paid",
    "ticket_price",
    "reminder_sent",
    "reminder_acknowledged",
    "reminder_open_rate",
    "event_total_registrations",
    "event_fill_ratio",
    "event_confirmed_ratio",
    "event_waitlisted_ratio",
    "registration_order_pct",
    "is_overbooked_signup",
    "prior_registrations_count",
    "prior_attended_count",
    "prior_no_show_count",
    "bayesian_prior_attendance_rate",
    "is_first_time_participant",
    "last_event_attended",
    "days_since_last_registration",
]

CATEGORICAL_FEATURES: list[str] = [
    "event_type",
    "format",
    "topic_category",
    "role_segment",
    "city_tier",
    "registration_status",
    "calendar_invite_status",
    "channel",
]


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pre-event temporal, schedule, and event-context features (no target used)."""
    out = df.copy()
    out["event_datetime"] = pd.to_datetime(out["event_datetime"])
    out["registration_datetime"] = pd.to_datetime(out["registration_datetime"])

    lead_hours = (
        (out["event_datetime"] - out["registration_datetime"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    out["lead_time_hours"] = lead_hours
    out["log_lead_time_hours"] = np.log1p(lead_hours)

    out["registered_hour"] = out["registration_datetime"].dt.hour.astype(float)
    out["registered_dow"] = out["registration_datetime"].dt.day_of_week.astype(float)
    out["event_hour"] = out["event_datetime"].dt.hour.astype(float)
    out["event_dow"] = out["event_datetime"].dt.day_of_week.astype(float)
    out["is_weekend"] = (out["event_dow"] >= 5).astype(float)
    out["is_evening"] = (out["event_hour"] >= 18).astype(float)
    out["is_early_morning"] = (out["event_hour"] <= 9).astype(float)

    if "reminder_open_rate" not in out.columns:
        out["reminder_open_rate"] = out["reminder_acknowledged"].astype(float)
    if "calendar_invite_status" not in out.columns:
        out["calendar_invite_status"] = np.where(
            out["reminder_acknowledged"] > 0, "accepted", "unknown"
        )

    # Event-level registration pressure known before the event begins
    event_totals = out.groupby("event_id")["registration_id"].transform("count").astype(float)
    confirmed_mask = out["registration_status"].isin(["confirmed", "early_bird"]).astype(float)
    waitlist_mask = (out["registration_status"] == "waitlisted").astype(float)

    out["event_total_registrations"] = event_totals
    out["event_fill_ratio"] = event_totals / out["capacity"].astype(float).clip(lower=1.0)
    out["event_confirmed_ratio"] = (
        confirmed_mask.groupby(out["event_id"]).transform("sum") / event_totals.clip(lower=1.0)
    )
    out["event_waitlisted_ratio"] = (
        waitlist_mask.groupby(out["event_id"]).transform("sum") / event_totals.clip(lower=1.0)
    )

    # Registration position within event queue (0 = earliest, 1 = latest)
    out = out.sort_values(
        ["event_datetime", "event_id", "registration_datetime", "registration_id"]
    ).reset_index(drop=True)
    ranks = out.groupby("event_id").cumcount().astype(float)
    out["registration_order_pct"] = np.where(
        event_totals > 1.0,
        ranks / (event_totals - 1.0),
        0.0,
    )
    out["is_overbooked_signup"] = ((ranks + 1.0) > out["capacity"].astype(float)).astype(float)

    return out


def add_causal_history_features(
    df: pd.DataFrame,
    global_prior_rate: float,
    bayesian_prior_weight: float = 3.0,
) -> pd.DataFrame:
    """Compute strictly causal participant attendance history features.

    For any row belonging to an event at timestamp `t`, ONLY registrations from
    events occurring strictly earlier (`event_datetime < t`) contribute to history.
    This guarantees zero leakage from future events or concurrent events.
    """
    out = df.sort_values(
        ["participant_id", "event_datetime", "event_id", "registration_datetime", "registration_id"]
    ).copy()

    n = len(out)
    prior_regs = np.zeros(n, dtype=float)
    prior_att = np.zeros(n, dtype=float)
    last_att = np.full(n, -1.0, dtype=float)
    days_since_last = np.full(n, -1.0, dtype=float)

    has_target = "attended" in out.columns

    p_ids = out["participant_id"].to_numpy()
    evt_dts = out["event_datetime"].to_numpy()
    reg_dts = out["registration_datetime"].to_numpy()
    att_vals = out["attended"].to_numpy() if has_target else np.zeros(n, dtype=float)

    # Track per-participant state grouped by strictly earlier event timestamps
    idx = 0
    while idx < n:
        pid = p_ids[idx]
        cum_regs = 0.0
        cum_att = 0.0
        prev_att = -1.0
        prev_reg_dt = None

        # Process participant's records grouped by identical event_datetime so
        # concurrent events never leak into one another
        while idx < n and p_ids[idx] == pid:
            cur_evt_dt = evt_dts[idx]
            batch_start = idx
            while idx < n and p_ids[idx] == pid and evt_dts[idx] == cur_evt_dt:
                prior_regs[idx] = cum_regs
                prior_att[idx] = cum_att
                last_att[idx] = prev_att
                if prev_reg_dt is not None:
                    delta_days = float((reg_dts[idx] - prev_reg_dt) / np.timedelta64(1, "D"))
                    days_since_last[idx] = max(0.0, delta_days)
                idx += 1

            # Update state AFTER finishing all rows at cur_evt_dt
            for b_i in range(batch_start, idx):
                cum_regs += 1.0
                if has_target:
                    cum_att += float(att_vals[b_i])
                    prev_att = float(att_vals[b_i])
                prev_reg_dt = reg_dts[b_i]

    # Targetless inference fallback: preserve pre-aggregated causal counts if supplied in input
    if not has_target and float(prior_regs.sum()) == 0.0 and "prior_registrations_count" in out.columns:
        pre_regs = pd.to_numeric(out["prior_registrations_count"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        att_col = "prior_attended_count" if "prior_attended_count" in out.columns else (
            "prior_attendances_count" if "prior_attendances_count" in out.columns else None
        )
        if pre_regs.sum() > 0.0 and att_col is not None:
            pre_att = np.minimum(
                pre_regs,
                pd.to_numeric(out[att_col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(),
            )
            prior_regs = pre_regs
            prior_att = pre_att
            last_att = np.where(prior_regs == 0.0, -1.0, np.where(prior_att > 0.0, 1.0, 0.0))
            days_col = "days_since_last_registration" if "days_since_last_registration" in out.columns else (
                "days_since_last_interaction" if "days_since_last_interaction" in out.columns else None
            )
            if days_col is not None:
                raw_days = pd.to_numeric(out[days_col], errors="coerce").fillna(-1.0).to_numpy()
                days_since_last = np.where(prior_regs == 0.0, -1.0, np.where(raw_days >= 0.0, raw_days, 21.0))

    out["prior_registrations_count"] = prior_regs
    out["prior_attended_count"] = prior_att
    out["prior_no_show_count"] = np.maximum(0.0, prior_regs - prior_att)
    out["bayesian_prior_attendance_rate"] = (
        prior_att + bayesian_prior_weight * global_prior_rate
    ) / (prior_regs + bayesian_prior_weight)
    out["is_first_time_participant"] = (prior_regs == 0.0).astype(float)
    out["last_event_attended"] = last_att
    out["days_since_last_registration"] = days_since_last

    # Restore standard chronological event order
    out = out.sort_values(
        ["event_datetime", "event_id", "registration_datetime", "registration_id"]
    ).reset_index(drop=True)
    return out


@dataclass
class FeatureBuilder:
    """Fits preprocessing pipeline on training events and transforms any split."""

    bayesian_prior_weight: float = 3.0
    global_prior_rate: float = 0.65
    preprocessor: ColumnTransformer | None = None
    feature_names_: list[str] | None = None

    def build_dataframe_features(
        self,
        full_df: pd.DataFrame,
        train_mask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Compute static + causal historical features over full timeline cleanly.

        When train_mask is provided, global_prior_rate is learned solely from
        training rows to avoid leaking validation/test base rates.
        """
        df_static = add_static_features(full_df)
        if train_mask is not None and "attended" in df_static.columns:
            # Align mask to sorted df_static using registration_id
            train_reg_ids = set(full_df.loc[train_mask, "registration_id"])
            mask_aligned = df_static["registration_id"].isin(train_reg_ids).to_numpy()
            if mask_aligned.any():
                self.global_prior_rate = float(df_static.loc[mask_aligned, "attended"].mean())
        elif "attended" in df_static.columns:
            self.global_prior_rate = float(df_static["attended"].mean())

        return add_causal_history_features(
            df_static,
            global_prior_rate=self.global_prior_rate,
            bayesian_prior_weight=self.bayesian_prior_weight,
        )

    def fit_preprocessor(self, train_feat_df: pd.DataFrame) -> ColumnTransformer:
        """Fit sklearn ColumnTransformer strictly on training feature matrix."""
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_pipe, NUMERIC_FEATURES),
                ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.preprocessor.fit(train_feat_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        self.feature_names_ = list(self.preprocessor.get_feature_names_out())
        return self.preprocessor

    def transform(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Transform a featured DataFrame into the numeric model matrix."""
        if self.preprocessor is None:
            raise RuntimeError("FeatureBuilder.fit_preprocessor must be called before transform.")
        return self.preprocessor.transform(feat_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
