"""Probability calibration and calibration error diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


@dataclass
class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator supporting Sigmoid (Platt) and Isotonic."""

    method: str = "auto"  # "none", "sigmoid", "isotonic", or "auto"
    selected_method_: str = "none"
    _platt: LogisticRegression | None = None
    _isotonic: IsotonicRegression | None = None

    def fit(self, y_val: np.ndarray, raw_probs_val: np.ndarray) -> "ProbabilityCalibrator":
        """Fit calibrator on validation raw probabilities."""
        y_val = np.asarray(y_val, dtype=int)
        raw_probs_val = np.clip(np.asarray(raw_probs_val, dtype=float), 1e-6, 1.0 - 1e-6)

        if self.method == "none":
            self.selected_method_ = "none"
            return self

        candidates: dict[str, tuple[float, object | None]] = {
            "none": (float(brier_score_loss(y_val, raw_probs_val)), None),
        }

        if self.method in ("sigmoid", "auto"):
            platt = LogisticRegression(C=1e6, solver="lbfgs")
            platt.fit(_logit(raw_probs_val).reshape(-1, 1), y_val)
            p_platt = platt.predict_proba(_logit(raw_probs_val).reshape(-1, 1))[:, 1]
            candidates["sigmoid"] = (float(brier_score_loss(y_val, p_platt)), platt)

        if self.method in ("isotonic", "auto"):
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(raw_probs_val, y_val)
            p_iso = iso.predict(raw_probs_val)
            candidates["isotonic"] = (float(brier_score_loss(y_val, p_iso)), iso)

        if self.method == "auto":
            best_name = min(candidates.keys(), key=lambda k: candidates[k][0])
        else:
            best_name = self.method

        self.selected_method_ = best_name
        if best_name == "sigmoid":
            self._platt = candidates["sigmoid"][1]  # type: ignore[assignment]
        elif best_name == "isotonic":
            self._isotonic = candidates["isotonic"][1]  # type: ignore[assignment]

        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply fitted calibration mapping to raw model probabilities."""
        raw_probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.selected_method_ == "sigmoid" and self._platt is not None:
            cal = self._platt.predict_proba(_logit(raw_probs).reshape(-1, 1))[:, 1]
        elif self.selected_method_ == "isotonic" and self._isotonic is not None:
            cal = self._isotonic.predict(raw_probs)
        else:
            cal = raw_probs
        return np.clip(cal, 1e-5, 1.0 - 1e-5)

    def compare_methods(self, y_eval: np.ndarray, raw_probs: np.ndarray) -> dict[str, dict[str, float]]:
        """Return Brier, LogLoss, and ECE before and after calibration."""
        cal_probs = self.transform(raw_probs)
        return {
            "uncalibrated": {
                "brier_score": float(brier_score_loss(y_eval, raw_probs)),
                "log_loss": float(log_loss(y_eval, np.clip(raw_probs, 1e-6, 1 - 1e-6))),
                "ece": expected_calibration_error(y_eval, raw_probs),
            },
            "calibrated": {
                "brier_score": float(brier_score_loss(y_eval, cal_probs)),
                "log_loss": float(log_loss(y_eval, np.clip(cal_probs, 1e-6, 1 - 1e-6))),
                "ece": expected_calibration_error(y_eval, cal_probs),
            },
        }
