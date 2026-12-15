"""Adapters to normalize real-world and educational CSVs into the canonical schema."""

from __future__ import annotations

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

from smart_event.data.schema import validate_canonical_df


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


def load_educational_events_as_canonical(csv_path: str | Path) -> pd.DataFrame:
    """Load educational_events.csv and normalize column names into canonical schema."""
    raw = pd.read_csv(csv_path)
    df = raw.copy()

    mode_map = {"In-Person": "in_person", "Virtual": "online", "Hybrid": "hybrid"}
    status_map = {
        "Confirmed": "confirmed",
        "Early-Bird": "early_bird",
        "Waitlisted": "waitlisted",
        "Pending": "pending_approval",
        "Cancelled": "waitlisted",
    }

    rem_sent = pd.to_numeric(df["reminder_emails_sent"], errors="coerce").fillna(0.0)
    rem_opened = pd.to_numeric(df["reminder_emails_opened"], errors="coerce").fillna(0.0)
    rem_open_rate = np.where(rem_sent > 0, rem_opened / rem_sent, 0.0)

    canonical = pd.DataFrame(
        {
            "registration_id": df["registration_id"].astype(str),
            "event_id": df["event_id"].astype(str),
            "event_title": df["event_title"].astype(str),
            "event_type": df["event_type"].astype(str).str.lower(),
            "format": df["delivery_mode"].map(mode_map).fillna("in_person"),
            "event_datetime": pd.to_datetime(df["event_datetime"]),
            "duration_hours": pd.to_numeric(df["duration_hours"], errors="coerce").fillna(2.0),
            "capacity": pd.to_numeric(df["event_capacity"], errors="raise").astype(int),
            "topic_category": df["event_topic"].astype(str),
            "is_paid": pd.to_numeric(df["is_paid"], errors="raise").astype(int),
            "ticket_price": pd.to_numeric(df["ticket_price"], errors="coerce").fillna(0.0),
            "participant_id": df["participant_id"].astype(str),
            "role_segment": df["participant_segment"].astype(str).str.lower(),
            "city_tier": df["city_tier"].astype(str).str.lower(),
            "registration_datetime": pd.to_datetime(df["registration_datetime"]),
            "registration_status": df["registration_status"].map(status_map).fillna("confirmed"),
            "reminder_sent": (rem_sent > 0).astype(int),
            "reminder_acknowledged": (
                (rem_opened > 0) | (df["calendar_invite_status"].astype(str) == "Accepted")
            ).astype(int),
            "reminder_open_rate": rem_open_rate,
            "calendar_invite_status": df["calendar_invite_status"].fillna("Unknown").astype(str).str.lower(),
            "channel": df["registration_channel"].fillna("website").astype(str).str.lower(),
            "attended": pd.to_numeric(df["attended"], errors="raise").astype(int),
        }
    )
    return validate_canonical_df(canonical, require_target=True)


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
