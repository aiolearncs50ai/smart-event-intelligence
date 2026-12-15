"""Model training, hyperparameter defaults, threshold optimization, and persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from smart_event.features.engineering import FeatureBuilder
from smart_event.models.calibration import ProbabilityCalibrator, expected_calibration_error


def _build_estimator(model_name: str, seed: int = 42):
    """Instantiate a classifier by canonical name."""
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1500, C=1.0, random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=260,
            max_depth=12,
            min_samples_leaf=8,
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=0.1,
            random_state=seed,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            min_child_samples=25,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=350,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=10,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            verbose=0,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def find_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric: str = "balanced_accuracy",
) -> float:
    """Sweep probability thresholds on validation set without collapsing to all-positive."""
    thresholds = np.linspace(0.25, 0.85, 121)
    best_thr = 0.50
    best_score = -1.0
    for thr in thresholds:
        preds = (probs >= thr).astype(int)
        if metric == "balanced_accuracy":
            score = float(balanced_accuracy_score(y_true, preds))
        elif metric == "mcc":
            score = float(matthews_corrcoef(y_true, preds))
        elif metric == "f1_macro":
            score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        elif metric == "f1":
            score = float(f1_score(y_true, preds, zero_division=0))
        else:
            p = precision_score(y_true, preds, zero_division=0)
            r = recall_score(y_true, preds, zero_division=0)
            score = 2 * p * r / max(1e-9, p + r)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def compute_oof_predictions(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Compute leak-free GroupKFold out-of-fold probabilities grouped by event_id."""
    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    gkf = GroupKFold(n_splits=k)
    oof = np.zeros(len(y_train), dtype=float)
    for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups):
        est = _build_estimator(model_name, seed=seed)
        est.fit(X_train[tr_idx], y_train[tr_idx])
        oof[va_idx] = est.predict_proba(X_train[va_idx])[:, 1]
    return oof


@dataclass
class TrainedArtifact:
    """Serializable bundle containing model, calibrator, feature builder, and metadata."""

    best_model_name: str
    estimator: object
    calibrator: ProbabilityCalibrator
    feature_builder: FeatureBuilder
    optimal_threshold: float
    overdispersion_phi: float
    leaderboard: pd.DataFrame


def _estimate_event_overdispersion(
    val_df: pd.DataFrame,
    cal_probs: np.ndarray,
) -> float:
    """Estimate residual event-level variance multiplier phi >= 1.0 on validation events.

    Accounts for correlated event shocks (weather, holidays, topic hype) beyond
    purely independent Poisson-Binomial variance sum(p_i * (1 - p_i)).
    """
    tmp = val_df[["event_id", "attended"]].copy()
    tmp["p"] = cal_probs
    tmp["var_ind"] = cal_probs * (1.0 - cal_probs)

    evt_stats = tmp.groupby("event_id").agg(
        actual=("attended", "sum"),
        expected=("p", "sum"),
        var_ind=("var_ind", "sum"),
    )
    if len(evt_stats) < 3:
        return 1.0

    # Pearson chi-square dispersion estimator capped at 6.0 for numerical stability
    chi2_ratios = ((evt_stats["actual"] - evt_stats["expected"]) ** 2) / evt_stats["var_ind"].clip(lower=1.0)
    raw_phi = float(chi2_ratios.mean())
    phi = float(np.clip(raw_phi, 1.0, 6.0))
    return phi


def train_and_select_models(
    train_feat_df: pd.DataFrame,
    val_feat_df: pd.DataFrame,
    feature_builder: FeatureBuilder,
    model_names: list[str],
    calibration_method: str = "auto",
    threshold_metric: str = "f1",
    seed: int = 42,
) -> TrainedArtifact:
    """Train candidate classifiers, calibrate probabilities, and select best on validation ROC-AUC/Brier."""
    feature_builder.fit_preprocessor(train_feat_df)
    X_train = feature_builder.transform(train_feat_df)
    y_train = train_feat_df["attended"].to_numpy(dtype=int)
    groups_train = train_feat_df["event_id"].to_numpy()

    X_val = feature_builder.transform(val_feat_df)
    y_val = val_feat_df["attended"].to_numpy(dtype=int)

    rows = []
    fitted_models: dict[str, tuple[object, ProbabilityCalibrator, float]] = {}

    for name in model_names:
        try:
            oof_probs = compute_oof_predictions(name, X_train, y_train, groups_train, n_splits=5, seed=seed)
            est = _build_estimator(name, seed=seed)
            est.fit(X_train, y_train)
            raw_val_probs = est.predict_proba(X_val)[:, 1]
        except (ImportError, OSError):
            continue

        # Fit calibrator on OOF predictions so validation metrics stay strictly unbiased
        calibrator = ProbabilityCalibrator(method=calibration_method)
        calibrator.fit(y_train, oof_probs)
        cal_val_probs = calibrator.transform(raw_val_probs)

        opt_thr = find_optimal_threshold(y_val, cal_val_probs, metric=threshold_metric)
        preds_opt = (cal_val_probs >= opt_thr).astype(int)

        row = {
            "model": name,
            "calibration": calibrator.selected_method_,
            "val_roc_auc": float(roc_auc_score(y_val, cal_val_probs)),
            "val_pr_auc": float(average_precision_score(y_val, cal_val_probs)),
            "val_brier_raw": float(brier_score_loss(y_val, raw_val_probs)),
            "val_brier_cal": float(brier_score_loss(y_val, cal_val_probs)),
            "val_log_loss": float(log_loss(y_val, cal_val_probs)),
            "val_ece_raw": expected_calibration_error(y_val, raw_val_probs),
            "val_ece_cal": expected_calibration_error(y_val, cal_val_probs),
            "val_f1_opt": float(f1_score(y_val, preds_opt, zero_division=0)),
            "val_balanced_acc": float(balanced_accuracy_score(y_val, preds_opt)),
            "val_mcc": float(matthews_corrcoef(y_val, preds_opt)),
            "val_precision": float(precision_score(y_val, preds_opt, zero_division=0)),
            "val_recall": float(recall_score(y_val, preds_opt, zero_division=0)),
            "optimal_threshold": opt_thr,
        }
        rows.append(row)
        fitted_models[name] = (est, calibrator, opt_thr)

    if not rows:
        raise RuntimeError("No candidate models could be trained. Check installed ML libraries.")

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(["val_brier_cal", "val_roc_auc"], ascending=[True, False])
        .reset_index(drop=True)
    )
    best_name = str(leaderboard.iloc[0]["model"])
    best_est, best_cal, best_thr = fitted_models[best_name]

    val_cal_probs = best_cal.transform(best_est.predict_proba(X_val)[:, 1])
    phi = _estimate_event_overdispersion(val_feat_df, val_cal_probs)

    return TrainedArtifact(
        best_model_name=best_name,
        estimator=best_est,
        calibrator=best_cal,
        feature_builder=feature_builder,
        optimal_threshold=best_thr,
        overdispersion_phi=phi,
        leaderboard=leaderboard,
    )


def save_artifact(artifact: TrainedArtifact, path: str | Path) -> Path:
    """Persist trained model bundle with joblib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out)
    return out


def load_artifact(path: str | Path) -> TrainedArtifact:
    """Load persisted model bundle."""
    return joblib.load(path)
