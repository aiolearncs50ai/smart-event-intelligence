"""Individual-level classification, probability quality, and SHAP diagnostics."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from smart_event.models.calibration import expected_calibration_error


def evaluate_individual_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification and probability calibration metrics on test data."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    preds_opt = (probs >= threshold).astype(int)
    preds_05 = (probs >= 0.50).astype(int)
    preds_all_attend = np.ones_like(y_true)

    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, probs)),
        "ece": expected_calibration_error(y_true, probs),
        "threshold_used": float(threshold),
        "precision": float(precision_score(y_true, preds_opt, zero_division=0)),
        "recall": float(recall_score(y_true, preds_opt, zero_division=0)),
        "f1": float(f1_score(y_true, preds_opt, zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds_opt, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds_opt)),
        "mcc": float(matthews_corrcoef(y_true, preds_opt)),
        "all_attend_f1": float(f1_score(y_true, preds_all_attend, zero_division=0)),
        "all_attend_balanced_acc": 0.50,
        "precision_at_0_5": float(precision_score(y_true, preds_05, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, preds_05, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_true, preds_05, zero_division=0)),
    }


def plot_calibration_curve(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Save reliability diagram comparing uncalibrated vs calibrated probabilities."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for label, probs in [("Uncalibrated", raw_probs), ("Calibrated", cal_probs)]:
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=f"{label} (Brier={brier:.4f})")

    ax.set_xlabel("Predicted Attendance Probability")
    ax.set_ylabel("Observed Attendance Fraction")
    ax.set_title("Probability Reliability Diagram (Unseen Test Events)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_roc_pr_curves(
    y_true: np.ndarray,
    probs: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Save side-by-side ROC and Precision-Recall curves."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec, rec, _ = precision_recall_curve(y_true, probs)
    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve (Unseen Events)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(rec, prec, linewidth=2, color="teal", label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].axhline(float(np.mean(y_true)), linestyle="--", color="gray", label="Base Rate")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_shap_summary(
    estimator: object,
    X_sample: np.ndarray,
    feature_names: list[str],
    out_path: str | Path,
    max_display: int = 15,
) -> Path | None:
    """Compute mean(|SHAP|) global feature importance and save horizontal bar chart."""
    try:
        import shap
    except ImportError:
        return None

    X_sub = X_sample[: min(250, len(X_sample))]
    try:
        explainer = shap.TreeExplainer(estimator)
        shap_vals = explainer.shap_values(X_sub)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    except Exception:
        try:
            explainer = shap.LinearExplainer(estimator, X_sub)
            shap_vals = explainer.shap_values(X_sub)
        except Exception:
            return None

    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    mean_abs = np.abs(arr).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-max_display:]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(np.array(feature_names)[top_idx], mean_abs[top_idx], color="#2a6f97")
    ax.set_xlabel("Mean |SHAP value| (Impact on Attendance Log-Odds)")
    ax.set_title("Top Drivers of Event Attendance")
    ax.grid(axis="x", alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
