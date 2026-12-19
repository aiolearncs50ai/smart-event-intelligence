"""Adapters to normalize real-world and educational CSVs into the canonical schema."""

from __future__ import annotations

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

from smart_event.data.schema import REQUIRED_COLUMNS, validate_canonical_df


MEDICAL_NOSHOW_MIRROR_URL = (
    "https://raw.githubusercontent.com/kb22/Medical-Appointment-No-Show-Prediction/master/data/dataset.csv"
)


def download_medical_noshow_csv(dest_path: str | Path) -> Path:
    """Download the public Medical Appointment No-Shows CSV mirror to dest_path."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(MEDICAL_NOSHOW_MIRROR_URL, dest)
    return dest


def normalize_educational_df(
    raw: pd.DataFrame,
    require_target: bool | None = None,
) -> pd.DataFrame:
    """Normalize raw educational-schema DataFrame (labeled or targetless) into canonical schema."""
    df = raw.copy()
    has_target = ("attended" in df.columns) if require_target is None else bool(require_target)

    mode_map = {"In-Person": "in_person", "Virtual": "online", "Hybrid": "hybrid"}
    status_map = {
        "Confirmed": "confirmed",
        "Early-Bird": "early_bird",
        "Waitlisted": "waitlisted",
        "Pending": "pending_approval",
        "Cancelled": "waitlisted",
    }

    if "event_datetime" in df.columns:
        event_dt = pd.to_datetime(df["event_datetime"])
    else:
        event_dt = pd.Series(pd.Timestamp("2026-12-20 10:00:00"), index=df.index)

    if "registration_datetime" in df.columns:
        reg_dt = pd.to_datetime(df["registration_datetime"])
    else:
        lead_d = pd.to_numeric(
            df.get("lead_time_days", pd.Series(7.0, index=df.index)),
            errors="coerce",
        ).fillna(7.0).clip(lower=0.0)
        reg_dt = event_dt - pd.to_timedelta(lead_d, unit="D")

    topic_s = df["event_topic"].astype(str) if "event_topic" in df.columns else pd.Series("Applied GenAI", index=df.index)
    title_s = (
        df["event_title"].astype(str)
        if "event_title" in df.columns
        else (df["event_id"].astype(str) + " - " + topic_s)
    )
    rem_sent = pd.to_numeric(
        df["reminder_emails_sent"] if "reminder_emails_sent" in df.columns else pd.Series(0.0, index=df.index),
        errors="coerce",
    ).fillna(0.0)
    rem_opened = pd.to_numeric(
        df["reminder_emails_opened"] if "reminder_emails_opened" in df.columns else pd.Series(0.0, index=df.index),
        errors="coerce",
    ).fillna(0.0)
    rem_open_rate = np.where(rem_sent > 0, rem_opened / rem_sent, 0.0)

    cal_raw = (
        df["calendar_invite_status"] if "calendar_invite_status" in df.columns else pd.Series("Unknown", index=df.index)
    ).fillna("Unknown").astype(str)
    chan_raw = (
        df["registration_channel"] if "registration_channel" in df.columns else pd.Series("website", index=df.index)
    ).fillna("website").astype(str)
    seg_raw = (
        df["participant_segment"] if "participant_segment" in df.columns else pd.Series("professional", index=df.index)
    ).fillna("professional").astype(str)
    city_raw = (
        df["city_tier"] if "city_tier" in df.columns else pd.Series("local", index=df.index)
    ).fillna("local").astype(str)

    fmt_mapped = df["delivery_mode"].map(mode_map).fillna(df["delivery_mode"].astype(str).str.lower())
    stat_mapped = df["registration_status"].map(status_map).fillna(df["registration_status"].astype(str).str.lower())

    data: dict[str, object] = {
        "registration_id": df["registration_id"].astype(str),
        "event_id": df["event_id"].astype(str),
        "event_title": title_s,
        "event_type": df["event_type"].astype(str).str.lower(),
        "format": fmt_mapped,
        "event_datetime": event_dt,
        "duration_hours": pd.to_numeric(
            df["duration_hours"] if "duration_hours" in df.columns else pd.Series(2.0, index=df.index),
            errors="coerce",
        ).fillna(2.0),
        "capacity": pd.to_numeric(df["event_capacity"], errors="raise").astype(int),
        "topic_category": topic_s,
        "is_paid": pd.to_numeric(df["is_paid"], errors="raise").astype(int),
        "ticket_price": pd.to_numeric(
            df["ticket_price"] if "ticket_price" in df.columns else pd.Series(0.0, index=df.index),
            errors="coerce",
        ).fillna(0.0),
        "participant_id": df["participant_id"].astype(str),
        "role_segment": seg_raw.str.lower(),
        "city_tier": city_raw.str.lower(),
        "registration_datetime": reg_dt,
        "registration_status": stat_mapped,
        "reminder_sent": (rem_sent > 0).astype(int),
        "reminder_acknowledged": ((rem_opened > 0) | (cal_raw.str.lower() == "accepted")).astype(int),
        "reminder_open_rate": rem_open_rate,
        "calendar_invite_status": cal_raw.str.lower(),
        "channel": chan_raw.str.lower(),
    }
    if has_target:
        data["attended"] = pd.to_numeric(df["attended"], errors="raise").astype(int)
    else:
        if "prior_registrations_count" in df.columns:
            data["prior_registrations_count"] = pd.to_numeric(
                df["prior_registrations_count"], errors="coerce"
            ).fillna(0.0).clip(lower=0.0)
        prior_att_col = (
            "prior_attended_count"
            if "prior_attended_count" in df.columns
            else ("prior_attendances_count" if "prior_attendances_count" in df.columns else None)
        )
        if prior_att_col is not None:
            data["prior_attended_count"] = pd.to_numeric(
                df[prior_att_col], errors="coerce"
            ).fillna(0.0).clip(lower=0.0)
        days_col = (
            "days_since_last_registration"
            if "days_since_last_registration" in df.columns
            else ("days_since_last_interaction" if "days_since_last_interaction" in df.columns else None)
        )
        if days_col is not None:
            data["days_since_last_registration"] = pd.to_numeric(
                df[days_col], errors="coerce"
            ).fillna(-1.0)

    canonical = pd.DataFrame(data)
    return validate_canonical_df(canonical, require_target=has_target)


def load_educational_events_as_canonical(
    csv_path: str | Path,
    require_target: bool | None = True,
) -> pd.DataFrame:
    """Load educational_events.csv and normalize column names into canonical schema."""
    return normalize_educational_df(pd.read_csv(csv_path), require_target=require_target)


def load_any_events_for_inference(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Load either canonical or educational-schema CSV/DataFrame for pre-event inference."""
    raw = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    canon_required = [c for c in REQUIRED_COLUMNS if c != "attended"]
    if all(col in raw.columns for col in canon_required):
        return validate_canonical_df(raw, require_target=("attended" in raw.columns))

    edu_required = {"registration_id", "event_id", "event_type", "delivery_mode", "event_capacity", "registration_status"}
    if edu_required.issubset(raw.columns):
        return normalize_educational_df(raw, require_target=("attended" in raw.columns))

    missing_canon = [c for c in canon_required if c not in raw.columns]
    raise ValueError(
        f"Input does not match canonical schema (missing {missing_canon}) or educational schema ({sorted(edu_required)})."
    )


def load_medical_noshow_as_canonical(
    csv_path: str | Path,
    min_session_size: int = 10,
    advance_only: bool = False,
) -> pd.DataFrame:
    """Map Medical Appointment No-Shows columns into the canonical event schema.

    Filters out invalid negative-age and negative-lead-time rows identified in EDA.
    When advance_only=True, restricts to lead_days >= 1 (excluding same-day walk-ins).
    """
    raw = pd.read_csv(csv_path)
    df = raw.copy()

    df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"]).dt.tz_localize(None)
    appt_day = pd.to_datetime(df["AppointmentDay"]).dt.tz_localize(None)

    sched_date = df["ScheduledDay"].dt.normalize()
    appt_date = appt_day.dt.normalize()
    lead_days = (appt_date - sched_date).dt.days

    # Clean invalid rows identified during EDA
    valid_mask = (lead_days >= 0) & (pd.to_numeric(df["Age"], errors="coerce") >= 0)
    if advance_only:
        valid_mask &= lead_days >= 1
    df = df[valid_mask].copy()

    appt_day = pd.to_datetime(df["AppointmentDay"]).dt.tz_localize(None)
    df["event_datetime"] = appt_day + pd.Timedelta(hours=9)
    df["registration_datetime"] = np.where(
        df["ScheduledDay"] > df["event_datetime"],
        df["event_datetime"],
        df["ScheduledDay"],
    )
    df["registration_datetime"] = pd.to_datetime(df["registration_datetime"])

    df["event_id"] = (
        "MED_"
        + appt_day.dt.strftime("%Y%m%d")
        + "_"
        + df["Neighbourhood"].astype(str).str.replace(r"[^A-Za-z0-9]+", "_", regex=True)
    )

    counts = df["event_id"].value_counts()
    valid_events = counts[counts >= min_session_size].index
    df = df[df["event_id"].isin(valid_events)].copy()

    event_sizes = df.groupby("event_id")["AppointmentID"].transform("count")
    df["capacity"] = np.maximum(10, (event_sizes * 0.90).round().astype(int))

    age = pd.to_numeric(df["Age"], errors="coerce").fillna(30).clip(lower=0)
    role_segment = np.where(
        age < 24,
        "student",
        np.where(age >= 60, "faculty", "professional"),
    )
    attended = (df["No-show"].astype(str).str.strip().str.lower() == "no").astype(int)

    canonical = pd.DataFrame(
        {
            "registration_id": "MREG_" + df["AppointmentID"].astype(str),
            "event_id": df["event_id"],
            "event_title": "Session - " + df["Neighbourhood"].astype(str),
            "event_type": "scheduled_session",
            "format": "in_person",
            "event_datetime": df["event_datetime"],
            "duration_hours": 4.0,
            "capacity": df["capacity"],
            "topic_category": df["Neighbourhood"].astype(str),
            "is_paid": (1 - pd.to_numeric(df["Scholarship"], errors="coerce").fillna(0).astype(int)).clip(0, 1),
            "ticket_price": 0.0,
            "participant_id": "MPAT_" + df["PatientId"].astype(str),
            "role_segment": role_segment,
            "city_tier": "local",
            "registration_datetime": df["registration_datetime"],
            "registration_status": "confirmed",
            "reminder_sent": pd.to_numeric(df["SMS_received"], errors="coerce").fillna(0).astype(int),
            "reminder_acknowledged": 0,
            "channel": "portal",
            "attended": attended,
        }
    )
    return validate_canonical_df(canonical, require_target=True)
