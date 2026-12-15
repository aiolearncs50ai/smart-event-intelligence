"""Realistic domain-faithful generator for educational event attendance datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from smart_event.data.schema import validate_canonical_df


EVENT_SPECS = {
    "workshop": {"cap_range": (25, 60), "dur_range": (2.0, 4.0), "base_logit": 0.45, "paid_prob": 0.35},
    "bootcamp": {"cap_range": (30, 70), "dur_range": (4.0, 8.0), "base_logit": 0.70, "paid_prob": 0.60},
    "seminar": {"cap_range": (70, 180), "dur_range": (1.5, 3.0), "base_logit": 0.15, "paid_prob": 0.15},
    "webinar": {"cap_range": (120, 350), "dur_range": (1.0, 2.0), "base_logit": -0.35, "paid_prob": 0.08},
}

TOPICS = [
    "Applied Machine Learning",
    "Data Engineering",
    "Product Strategy",
    "Academic Research Methods",
    "Cloud & DevOps",
    "Entrepreneurship",
    "UX & Design Thinking",
]

CHANNELS = ["email", "university_portal", "social", "referral"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


@dataclass
class GeneratorConfig:
    seed: int = 42
    n_events: int = 280
    n_participants: int = 6500
    start_date: str = "2025-01-01"
    end_date: str = "2026-11-30"


def generate_educational_events_dataset(
    cfg: GeneratorConfig | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a longitudinal multi-event dataset with realistic attendance behavior.

    Models latent participant reliability, lead-time decay, schedule friction,
    paid-ticket commitment, registration status (including waitlists), reminders,
    and correlated event-level shocks producing realistic overdispersion.
    """
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)

    # 1. Generate Participant Pool with latent behavioral reliability
    participant_ids = [f"P_{i:05d}" for i in range(1, cfg.n_participants + 1)]
    roles = rng.choice(
        ["student", "professional", "faculty", "external"],
        size=cfg.n_participants,
        p=[0.46, 0.34, 0.10, 0.10],
    )
    city_tiers = rng.choice(
        ["local", "regional", "remote"],
        size=cfg.n_participants,
        p=[0.62, 0.25, 0.13],
    )
    # Bimodal/skewed reliability: most decent, some chronic no-shows, some super reliable
    latent_reliability = rng.normal(loc=0.0, scale=0.85, size=cfg.n_participants)
    role_shift = np.where(roles == "faculty", 0.35, np.where(roles == "professional", 0.15, 0.0))
    latent_reliability = latent_reliability + role_shift
    # Activity propensity controls how many events a participant signs up for
    activity_weights = rng.gamma(shape=1.4, scale=1.0, size=cfg.n_participants)
    activity_probs = activity_weights / activity_weights.sum()

    participants_df = pd.DataFrame(
        {
            "participant_id": participant_ids,
            "role_segment": roles,
            "city_tier": city_tiers,
            "latent_reliability": latent_reliability,
        }
    )

    # 2. Generate Chronological Events
    start_ts = pd.Timestamp(cfg.start_date)
    end_ts = pd.Timestamp(cfg.end_date)
    total_days = max(1, (end_ts - start_ts).days)
    event_day_offsets = np.sort(rng.integers(0, total_days, size=cfg.n_events))

    event_types = rng.choice(
        list(EVENT_SPECS.keys()),
        size=cfg.n_events,
        p=[0.35, 0.20, 0.25, 0.20],
    )

    records: list[dict] = []
    reg_counter = 1

    for idx in range(cfg.n_events):
        event_id = f"EVT_{idx + 1:04d}"
        etype = str(event_types[idx])
        spec = EVENT_SPECS[etype]

        if etype == "webinar":
            fmt = "online"
        elif etype == "bootcamp":
            fmt = rng.choice(["in_person", "hybrid"], p=[0.75, 0.25])
        else:
            fmt = rng.choice(["in_person", "hybrid", "online"], p=[0.65, 0.20, 0.15])

        hour = int(rng.choice([9, 10, 11, 14, 15, 17, 18, 19], p=[0.10, 0.16, 0.12, 0.18, 0.14, 0.14, 0.10, 0.06]))
        event_dt = start_ts + pd.Timedelta(days=int(event_day_offsets[idx]), hours=hour)
        duration = float(np.round(rng.uniform(*spec["dur_range"]) * 2) / 2)
        capacity = int(rng.integers(*spec["cap_range"]))
        topic = str(rng.choice(TOPICS))
        is_paid = int(rng.random() < spec["paid_prob"])
        ticket_price = float(np.round(rng.choice([15, 25, 45, 75, 120]), 2)) if is_paid else 0.0

        # Demand factor: some events are oversubscribed (triggers waitlist), others underfilled
        demand_mult = rng.lognormal(mean=0.05, sigma=0.35)
        n_regs = int(np.clip(round(capacity * demand_mult), max(10, int(capacity * 0.4)), int(capacity * 1.65)))
        n_regs = min(n_regs, cfg.n_participants)

        # Correlated event-level unobservable shock (weather, competing deadline, etc.)
        event_shock = float(rng.normal(loc=0.0, scale=0.48))

        # Sample distinct participants for this event weighted by activity propensity
        chosen_indices = rng.choice(
            cfg.n_participants,
            size=n_regs,
            replace=False,
            p=activity_probs,
        )

        # Generate registration lead times (hours before event), sorted chronologically
        lead_hours_raw = rng.gamma(shape=1.6, scale=140.0, size=n_regs)
        lead_hours_raw = np.clip(lead_hours_raw, 1.0, 24.0 * 60.0)
        lead_hours_sorted = np.sort(lead_hours_raw)[::-1]  # Earliest registration first

        dow = event_dt.dayofweek  # 0=Mon, 6=Sun
        is_weekend = int(dow >= 5)
        is_late_evening = int(hour >= 18)
        is_early_morning = int(hour <= 9)

        for signup_order, (p_idx, lead_h) in enumerate(zip(chosen_indices, lead_hours_sorted)):
            p_row = participants_df.iloc[p_idx]
            reg_dt = event_dt - pd.Timedelta(hours=float(lead_h))

            # Registration status tied realistically to order vs capacity and lead time
            if signup_order >= int(capacity * 1.05):
                reg_status = "waitlisted"
            elif lead_h >= 24 * 21 and rng.random() < 0.45:
                reg_status = "early_bird"
            elif rng.random() < 0.09:
                reg_status = "pending_approval"
            else:
                reg_status = "confirmed"

            channel = str(rng.choice(CHANNELS, p=[0.40, 0.28, 0.20, 0.12]))
            reminder_sent = int(lead_h >= 18 and rng.random() < 0.82)
            # Engagement correlation: reliable participants are more likely to confirm reminder
            ack_prob = _sigmoid(0.6 * p_row["latent_reliability"] - 0.15) if reminder_sent else 0.0
            reminder_ack = int(reminder_sent and (rng.random() < ack_prob))

            # --- True Causal Attendance Probability ---
            logit = spec["base_logit"]
            logit += 0.90 * p_row["latent_reliability"]
            logit += event_shock

            # Paid commitment effect
            if is_paid:
                logit += 0.85 + 0.004 * ticket_price

            # Format x Distance friction
            if fmt == "in_person":
                if p_row["city_tier"] == "remote":
                    logit -= 1.05
                elif p_row["city_tier"] == "regional":
                    logit -= 0.40
            elif fmt == "hybrid" and p_row["city_tier"] == "remote":
                logit += 0.15

            # Lead time non-linear effect: very early signups forget; sweet spot 2-10 days
            lead_days = lead_h / 24.0
            if lead_days > 25:
                logit -= 0.45 * np.log1p((lead_days - 25.0) / 10.0)
            elif 1.0 <= lead_days <= 7.0:
                logit += 0.25

            # Schedule friction
            if is_weekend and fmt == "in_person":
                logit -= 0.30
            if is_late_evening and p_row["role_segment"] == "professional" and fmt == "in_person":
                logit -= 0.25
            if is_early_morning and p_row["role_segment"] == "student":
                logit -= 0.30
            if duration >= 5.0:
                logit -= 0.20

            # Registration status effects
            if reg_status == "waitlisted":
                logit -= 1.65
            elif reg_status == "pending_approval":
                logit -= 0.75
            elif reg_status == "early_bird":
                logit += 0.10

            # Channel & reminder effects
            if channel == "referral":
                logit += 0.30
            elif channel == "social":
                logit -= 0.20

            if reminder_sent:
                logit += 0.25
            if reminder_ack:
                logit += 0.75

            prob_attend = float(_sigmoid(np.array([logit]))[0])
            attended = int(rng.random() < prob_attend)

            records.append(
                {
                    "registration_id": f"REG_{reg_counter:07d}",
                    "event_id": event_id,
                    "event_title": f"{topic} {etype.title()} #{idx + 1}",
                    "event_type": etype,
                    "format": fmt,
                    "event_datetime": event_dt,
                    "duration_hours": duration,
                    "capacity": capacity,
                    "topic_category": topic,
                    "is_paid": is_paid,
                    "ticket_price": ticket_price,
                    "participant_id": p_row["participant_id"],
                    "role_segment": p_row["role_segment"],
                    "city_tier": p_row["city_tier"],
                    "registration_datetime": reg_dt,
                    "registration_status": reg_status,
                    "reminder_sent": reminder_sent,
                    "reminder_acknowledged": reminder_ack,
                    "channel": channel,
                    "attended": attended,
                }
            )
            reg_counter += 1

    df = pd.DataFrame.from_records(records)
    df = validate_canonical_df(df, require_target=True)

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def generate_clean_educational_events(
    output_path: str | Path = "data/raw/educational_events.csv",
    n_events: int = 150,
    n_participants: int = 4500,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate the rich 30-column longitudinal educational_events.csv dataset."""
    from smart_event.data.adapters import load_educational_events_as_canonical

    rng = np.random.default_rng(seed)
    p_ids = [f"USR-{i:04d}" for i in range(1, n_participants + 1)]
    segments = rng.choice(["Enterprise", "Startup", "Student", "Academic", "Freelance"], size=n_participants, p=[0.28, 0.22, 0.28, 0.12, 0.10])
    city_tiers = rng.choice(["Local", "Regional", "Remote"], size=n_participants, p=[0.60, 0.25, 0.15])
    latent_rel = rng.normal(0.0, 0.85, size=n_participants) + np.where(segments == "Academic", 0.30, np.where(segments == "Enterprise", 0.15, 0.0))
    act_weights = rng.gamma(shape=1.45, scale=1.0, size=n_participants)
    act_probs = act_weights / act_weights.sum()

    p_regs = np.zeros(n_participants, dtype=int)
    p_atts = np.zeros(n_participants, dtype=int)
    p_last_dt: list[pd.Timestamp | None] = [None] * n_participants

    start_ts, end_ts = pd.Timestamp("2025-01-05"), pd.Timestamp("2026-11-25")
    offsets = np.sort(rng.integers(0, (end_ts - start_ts).days, size=n_events))
    etypes = rng.choice(list(EVENT_SPECS.keys()), size=n_events, p=[0.35, 0.20, 0.25, 0.20])

    records: list[dict] = []
    reg_counter = 1001
    for idx in range(n_events):
        etype_low = str(etypes[idx])
        etype = etype_low.title()
        spec = EVENT_SPECS[etype_low]
        topic = str(rng.choice(TOPICS))
        mode = "Virtual" if etype == "Webinar" else str(rng.choice(["In-Person", "Hybrid", "Virtual"], p=[0.55, 0.25, 0.20]))
        slot = str(rng.choice(["Morning", "Afternoon", "Evening"], p=[0.42, 0.33, 0.25]))
        event_dt = start_ts + pd.Timedelta(days=int(offsets[idx]), hours={"Morning": 10, "Afternoon": 14, "Evening": 18}[slot])
        capacity = int(rng.integers(*spec["cap_range"]))
        is_paid = int(rng.random() < spec["paid_prob"])
        ticket_price = float(rng.choice([49.0, 99.0, 149.0, 199.0, 249.0])) if is_paid else 0.0
        n_regs = int(np.clip(round(capacity * rng.lognormal(0.02, 0.30)), max(12, int(capacity * 0.5)), min(n_participants, int(capacity * 1.38))))
        event_shock = float(rng.normal(0.0, 0.45))
        chosen_idx = rng.choice(n_participants, size=n_regs, replace=False, p=act_probs)
        lead_days_arr = np.sort(np.clip(rng.gamma(1.6, 8.5, size=n_regs).round().astype(int), 1, 60))[::-1]
        batch_updates: list[tuple[int, int, pd.Timestamp]] = []

        for order_i, (p_i, lead_d) in enumerate(zip(chosen_idx, lead_days_arr)):
            reg_dt = event_dt - pd.Timedelta(days=int(lead_d), hours=int(rng.integers(1, 12)))
            reg_status = "Waitlisted" if order_i >= capacity else ("Early-Bird" if lead_d >= 20 and rng.random() < 0.35 else ("Pending" if rng.random() < 0.07 else "Confirmed"))
            rem_sent = int(rng.choice([1, 2, 3], p=[0.15, 0.35, 0.50])) if lead_d >= 2 else int(rng.choice([0, 1], p=[0.4, 0.6]))
            rem_opened = int(rng.binomial(rem_sent, float(_sigmoid(np.array([0.55 * latent_rel[p_i] + 0.15]))[0]))) if rem_sent > 0 else 0
            cal_status = str(rng.choice(["Accepted", "Tentative", "No Response", "Declined"], p=[0.62, 0.18, 0.15, 0.05] if latent_rel[p_i] > 0 else [0.38, 0.22, 0.28, 0.12]))
            prior_r, prior_a = int(p_regs[p_i]), int(p_atts[p_i])
            logit = spec["base_logit"] + 0.85 * latent_rel[p_i] + event_shock + (0.85 + 0.002 * ticket_price if is_paid else 0.0)
            if mode == "In-Person":
                logit -= 0.95 if city_tiers[p_i] == "Remote" else (0.35 if city_tiers[p_i] == "Regional" else 0.0)
            if reg_status == "Waitlisted":
                logit -= 1.60
            elif reg_status == "Pending":
                logit -= 0.75
            if cal_status == "Accepted":
                logit += 0.55
            elif cal_status == "Declined":
                logit -= 1.35
            logit += 0.28 * rem_opened
            attended = int(rng.random() < float(_sigmoid(np.array([logit]))[0]))
            records.append({
                "registration_id": f"REG-{reg_counter:06d}", "event_id": f"EVT-{idx + 1:03d}", "event_title": f"{topic} {etype} #{idx + 1}",
                "event_type": etype, "event_topic": topic, "delivery_mode": mode, "event_capacity": capacity, "event_datetime": event_dt,
                "event_day_of_week": event_dt.day_name(), "event_time_slot": slot, "is_weekend": int(event_dt.day_of_week >= 5),
                "duration_hours": float(np.round(rng.uniform(*spec["dur_range"]) * 2) / 2), "is_paid": is_paid, "ticket_price": ticket_price,
                "registration_datetime": reg_dt, "lead_time_days": int(lead_d), "participant_id": p_ids[p_i],
                "participant_segment": str(segments[p_i]), "city_tier": str(city_tiers[p_i]),
                "registration_channel": str(rng.choice(["Direct Email", "LinkedIn", "Website", "University Portal", "Referral"])),
                "registration_status": reg_status, "prior_registrations_count": prior_r, "prior_attendances_count": prior_a,
                "historical_attendance_rate": round(prior_a / prior_r, 2) if prior_r > 0 else np.nan,
                "days_since_last_interaction": max(0, int((reg_dt - p_last_dt[p_i]).days)) if p_last_dt[p_i] is not None else np.nan,
                "reminder_emails_sent": rem_sent, "reminder_emails_opened": rem_opened, "calendar_invite_status": cal_status,
                "event_fill_ratio_at_registration": round((order_i + 1) / capacity, 2), "attended": attended,
            })
            reg_counter += 1
            batch_updates.append((int(p_i), attended, reg_dt))
        for p_i, att, r_dt in batch_updates:
            p_regs[p_i] += 1
            p_atts[p_i] += att
            p_last_dt[p_i] = r_dt

    df_raw = pd.DataFrame.from_records(records)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(out, index=False)
    return load_educational_events_as_canonical(out)
