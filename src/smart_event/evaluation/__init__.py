"""Individual classification, calibration, and event-level capacity evaluation."""

from smart_event.evaluation.event_eval import (
    compare_capacity_policies,
    evaluate_event_forecasts,
    plot_event_forecasts,
)
from smart_event.evaluation.metrics import (
    evaluate_individual_predictions,
    plot_calibration_curve,
    plot_roc_pr_curves,
    plot_shap_summary,
)

__all__ = [
    "evaluate_individual_predictions",
    "plot_calibration_curve",
    "plot_roc_pr_curves",
    "plot_shap_summary",
    "evaluate_event_forecasts",
    "compare_capacity_policies",
    "plot_event_forecasts",
]
