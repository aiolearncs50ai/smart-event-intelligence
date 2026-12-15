"""Event-level aggregation, uncertainty quantification, and capacity optimization."""

from smart_event.capacity.planner import (
    CapacityPlanConfig,
    EventCapacityForecast,
    build_event_capacity_forecasts,
    evaluate_operational_cost,
    overdispersed_attendance_pmf,
    poisson_binomial_pmf,
)

__all__ = [
    "CapacityPlanConfig",
    "EventCapacityForecast",
    "build_event_capacity_forecasts",
    "evaluate_operational_cost",
    "overdispersed_attendance_pmf",
    "poisson_binomial_pmf",
]
