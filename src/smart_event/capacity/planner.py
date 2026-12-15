"""Probabilistic event attendance aggregation and cost-aware capacity planning."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class CapacityPlanConfig:
    overflow_cost: float = 2.5
    empty_seat_cost: float = 1.0
    underutilization_threshold: float = 0.70
    overflow_alert_prob: float = 0.25


@dataclass(frozen=True)
class EventCapacityForecast:
    event_id: str
    event_title: str
    event_datetime: str
    capacity: int
    total_registrations: int
    confirmed_registrations: int
    waitlisted_registrations: int
    expected_attendees: float
    std_attendees: float
    ci_80_low: int
    ci_80_high: int
    ci_95_low: int
    ci_95_high: int
    overflow_probability: float
    underutilization_probability: float
    expected_empty_seats: float
    expected_overflow_guests: float
    expected_cost: float
    optimal_waitlist_promote: int
    recommended_catering_count: int
    recommendation_code: str
    recommendation_text: str


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    """Compute exact Poisson-Binomial PMF over k in {0, ..., M}.

    Uses dynamic programming for M <= 1500 and an accurate discretized
    Normal approximation for larger event sizes.
    """
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return np.array([1.0], dtype=float)

    if m > 1500:
        mu = float(p.sum())
        sigma = float(np.sqrt(max(1e-6, np.sum(p * (1.0 - p)))))
        k = np.arange(m + 1, dtype=float)
        pmf = norm.cdf(k + 0.5, loc=mu, scale=sigma) - norm.cdf(k - 0.5, loc=mu, scale=sigma)
        pmf[0] += norm.cdf(-0.5, loc=mu, scale=sigma)
        pmf[-1] += 1.0 - norm.cdf(m + 0.5, loc=mu, scale=sigma)
        return pmf / pmf.sum()

    dp = np.zeros(m + 1, dtype=float)
    dp[0] = 1.0
    for i, pi in enumerate(p):
        # Update slice 0..i+1 in reverse order to avoid overwriting prior values
        prev = dp[: i + 1].copy()
        dp[: i + 1] = prev * (1.0 - pi)
        dp[1 : i + 2] += prev * pi
    total = dp.sum()
    if total > 0:
        dp /= total
    return dp


def overdispersed_attendance_pmf(
    probs: np.ndarray,
    overdispersion_phi: float = 1.0,
) -> np.ndarray:
    """Adjust Poisson-Binomial PMF for empirical event-level overdispersion phi >= 1."""
    pb_pmf = poisson_binomial_pmf(probs)
    m = len(probs)
    if m == 0 or overdispersion_phi <= 1.02:
        return pb_pmf

    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    var_pb = float(np.sum(p * (1.0 - p)))
    extra_var = max(0.0, (overdispersion_phi - 1.0) * var_pb)
    if extra_var <= 1e-4:
        return pb_pmf

    extra_std = float(np.sqrt(extra_var))
    half_width = int(min(m, max(3, np.ceil(4.0 * extra_std))))
    offsets = np.arange(-half_width, half_width + 1, dtype=float)
    kernel = norm.cdf(offsets + 0.5, loc=0.0, scale=extra_std) - norm.cdf(
        offsets - 0.5, loc=0.0, scale=extra_std
    )
    kernel /= kernel.sum()

    conv = np.convolve(pb_pmf, kernel, mode="full")
    # Fold boundary tails smoothly back onto [0, M]
    left_overflow = conv[:half_width].sum()
    right_overflow = conv[half_width + m + 1 :].sum()
    pmf = conv[half_width : half_width + m + 1].copy()
    pmf[0] += left_overflow
    pmf[-1] += right_overflow
    pmf /= pmf.sum()
    return pmf


def _pmf_quantile(cdf: np.ndarray, q: float) -> int:
    return int(np.searchsorted(cdf, q, side="left"))


def evaluate_operational_cost(
    pmf: np.ndarray,
    capacity: int,
    cfg: CapacityPlanConfig,
) -> dict[str, float]:
    """Compute expected empty seats, overflow guests, and asymmetric cost from PMF."""
    k = np.arange(len(pmf), dtype=float)
    empty = np.maximum(0.0, capacity - k)
    overflow = np.maximum(0.0, k - capacity)

    exp_empty = float(np.sum(pmf * empty))
    exp_overflow = float(np.sum(pmf * overflow))
    exp_cost = cfg.empty_seat_cost * exp_empty + cfg.overflow_cost * exp_overflow
    p_overflow = float(pmf[k > capacity].sum()) if capacity < len(pmf) - 1 else 0.0
    under_cap = int(np.floor(cfg.underutilization_threshold * capacity))
    p_under = float(pmf[k < under_cap].sum()) if under_cap > 0 else 0.0

    return {
        "expected_empty_seats": exp_empty,
        "expected_overflow_guests": exp_overflow,
        "expected_cost": exp_cost,
        "overflow_probability": p_overflow,
        "underutilization_probability": p_under,
    }


def build_event_capacity_forecasts(
    df_with_probs: pd.DataFrame,
    prob_col: str = "pred_prob",
    overdispersion_phi: float = 1.0,
    cfg: CapacityPlanConfig | None = None,
) -> pd.DataFrame:
    """Aggregate individual registration probabilities into event-level capacity plans."""
    cfg = cfg or CapacityPlanConfig()
    rows: list[dict] = []

    for event_id, grp in df_with_probs.groupby("event_id", sort=False):
        probs = grp[prob_col].to_numpy(dtype=float)
        capacity = int(grp["capacity"].iloc[0])
        title = str(grp["event_title"].iloc[0])
        evt_dt = str(grp["event_datetime"].iloc[0])

        n_total = len(grp)
        n_waitlisted = int((grp["registration_status"] == "waitlisted").sum())
        n_confirmed = n_total - n_waitlisted

        # Active pool (non-waitlisted) vs all registered
        pmf = overdispersed_attendance_pmf(probs, overdispersion_phi=overdispersion_phi)
        cdf = np.cumsum(pmf)

        k_vals = np.arange(len(pmf), dtype=float)
        expected_n = float(np.sum(pmf * k_vals))
        var_n = float(np.sum(pmf * ((k_vals - expected_n) ** 2)))
        std_n = float(np.sqrt(max(0.0, var_n)))

        ci_80_lo = _pmf_quantile(cdf, 0.10)
        ci_80_hi = _pmf_quantile(cdf, 0.90)
        ci_95_lo = _pmf_quantile(cdf, 0.025)
        ci_95_hi = _pmf_quantile(cdf, 0.975)

        cost_metrics = evaluate_operational_cost(pmf, capacity, cfg)

        # Optimize promoting waitlisted registrants (if waitlist exists)
        best_promote = 0
        if n_waitlisted > 0:
            active_probs = grp.loc[grp["registration_status"] != "waitlisted", prob_col].to_numpy(dtype=float)
            wait_probs = np.sort(
                grp.loc[grp["registration_status"] == "waitlisted", prob_col].to_numpy(dtype=float)
            )[::-1]
            # Promoting a waitlisted user lifts their attendance odds from waitlisted to confirmed (~+0.25 prob proxy)
            promoted_lift_probs = np.clip(wait_probs + 0.25, 0.05, 0.95)

            base_pmf = overdispersed_attendance_pmf(
                np.concatenate([active_probs, wait_probs]), overdispersion_phi=overdispersion_phi
            )
            best_cost = evaluate_operational_cost(base_pmf, capacity, cfg)["expected_cost"]

            for k_prom in range(1, len(wait_probs) + 1):
                cand_probs = np.concatenate(
                    [active_probs, promoted_lift_probs[:k_prom], wait_probs[k_prom:]]
                )
                cand_pmf = overdispersed_attendance_pmf(cand_probs, overdispersion_phi=overdispersion_phi)
                cand_metrics = evaluate_operational_cost(cand_pmf, capacity, cfg)
                if (
                    cand_metrics["expected_cost"] < best_cost
                    and cand_metrics["overflow_probability"] <= cfg.overflow_alert_prob
                ):
                    best_cost = cand_metrics["expected_cost"]
                    best_promote = k_prom

        # Actionable recommendation logic
        if cost_metrics["overflow_probability"] >= cfg.overflow_alert_prob:
            rec_code = "PREPARE_OVERFLOW"
            rec_text = (
                f"High overflow risk ({cost_metrics['overflow_probability']:.0%}). "
                f"Expected {expected_n:.1f} vs capacity {capacity}; freeze waitlist & prepare overflow."
            )
        elif best_promote > 0:
            rec_code = "INVITE_FROM_WAITLIST"
            rec_text = (
                f"Under-capacity expected ({expected_n:.1f}/{capacity}). "
                f"Safely promote top {best_promote} waitlisted registrants."
            )
        elif ci_95_hi < int(0.65 * capacity):
            rec_code = "DOWNSIZE_VENUE"
            rec_text = (
                f"Low fill expected (95% upper bound {ci_95_hi} < 65% of {capacity}). "
                f"Consider moving to a smaller room (~{max(15, ci_95_hi + 5)} seats)."
            )
        else:
            rec_code = "OPTIMAL_CAPACITY"
            rec_text = (
                f"Well-aligned with capacity {capacity}. Plan catering/seats for "
                f"{int(round(expected_n))} (80% band: {ci_80_lo}-{ci_80_hi})."
            )

        rec_catering = int(min(capacity + 5, max(1, round(expected_n + 0.5 * std_n))))

        row = {
            "event_id": str(event_id),
            "event_title": title,
            "event_datetime": evt_dt,
            "capacity": capacity,
            "total_registrations": n_total,
            "confirmed_registrations": n_confirmed,
            "waitlisted_registrations": n_waitlisted,
            "expected_attendees": round(expected_n, 2),
            "std_attendees": round(std_n, 2),
            "ci_80_low": ci_80_lo,
            "ci_80_high": ci_80_hi,
            "ci_95_low": ci_95_lo,
            "ci_95_high": ci_95_hi,
            "overflow_probability": round(cost_metrics["overflow_probability"], 4),
            "underutilization_probability": round(cost_metrics["underutilization_probability"], 4),
            "expected_empty_seats": round(cost_metrics["expected_empty_seats"], 2),
            "expected_overflow_guests": round(cost_metrics["expected_overflow_guests"], 2),
            "expected_cost": round(cost_metrics["expected_cost"], 2),
            "optimal_waitlist_promote": best_promote,
            "recommended_catering_count": rec_catering,
            "recommendation_code": rec_code,
            "recommendation_text": rec_text,
        }
        if "attended" in grp.columns:
            actual = int(grp["attended"].sum())
            row["actual_attendees"] = actual
            row["abs_error"] = abs(actual - expected_n)
            row["covered_80"] = int(ci_80_lo <= actual <= ci_80_hi)
            row["covered_95"] = int(ci_95_lo <= actual <= ci_95_hi)

        rows.append(row)

    return pd.DataFrame(rows)
