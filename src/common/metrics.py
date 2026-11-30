"""Evaluation metrics for 11-class skin lesion classification (ISIC MILK10k)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

MILK10K_CLASSES: Tuple[str, ...] = (
    "AKIEC",
    "BCC",
    "BEN_OTH",
    "BKL",
    "DF",
    "INF",
    "MAL_OTH",
    "MEL",
    "NV",
    "SCCKA",
    "VASC",
)


@dataclass
class MetricReport:
    """Container for per-class, macro-averaged, and multiclass metrics."""

    per_class: Dict[str, Dict[str, float]]
    macro_mean: Dict[str, float]
    argmax_macro_f1: float
    balanced_accuracy: float
    confusion_matrix: np.ndarray


def partial_auc_above_sensitivity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    min_sensitivity: float = 0.80,
) -> float:
    """Compute normalized partial ROC-AUC in the region where Sensitivity (TPR) >= min_sensitivity.

    Follows the ISIC challenge definition ("AUC, Sens > 80%"):
    integrates (1 - FPR) with respect to TPR over [min_sensitivity, 1.0],
    divided by (1.0 - min_sensitivity) so the score lies in [0.0, 1.0].
    """
    if not (0.0 <= min_sensitivity < 1.0):
        raise ValueError(f"min_sensitivity must be in [0, 1), got {min_sensitivity}")

    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true, y_score)

    # Ensure strictly increasing TPR grid by interpolating FPR at min_sensitivity
    if tpr[0] > min_sensitivity:
        fpr_at_min = float(fpr[0])
    else:
        fpr_at_min = float(np.interp(min_sensitivity, tpr, fpr))

    mask = tpr > min_sensitivity
    tpr_sub = np.concatenate(([min_sensitivity], tpr[mask]))
    fpr_sub = np.concatenate(([fpr_at_min], fpr[mask]))

    # Specificity = 1 - FPR; integrate specificity over TPR in [min_sensitivity, 1.0]
    specificity_sub = 1.0 - fpr_sub
    raw_area = float(auc(tpr_sub, specificity_sub))
    return raw_area / (1.0 - min_sensitivity)


def _binary_threshold_metrics(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
) -> Dict[str, float]:
    """Compute thresholded binary classification metrics for one class."""
    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "dice": float(dice),
        "ppv": float(ppv),
        "npv": float(npv),
    }


def _to_one_hot(y_true: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert 1D integer labels (N,) or 2D binary indicator matrix (N, C) to (N, C) int."""
    y_true = np.asarray(y_true)
    if y_true.ndim == 1:
        if np.any((y_true < 0) | (y_true >= num_classes)):
            raise ValueError(f"Class indices must be in [0, {num_classes - 1}]")
        one_hot = np.zeros((y_true.shape[0], num_classes), dtype=np.int64)
        one_hot[np.arange(y_true.shape[0]), y_true.astype(np.int64)] = 1
        return one_hot
    if y_true.ndim == 2 and y_true.shape[1] == num_classes:
        return (y_true > 0).astype(np.int64)
    raise ValueError(f"Expected y_true of shape (N,) or (N, {num_classes}), got {y_true.shape}")


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = MILK10K_CLASSES,
    threshold: float = 0.5,
    min_sensitivity: float = 0.80,
) -> MetricReport:
    """Compute one-vs-rest per-class metrics, macro means, and argmax multiclass metrics.

    Args:
        y_true: Ground-truth labels of shape (N,) with integer indices or (N, C) binary indicators.
        y_prob: Predicted probabilities of shape (N, C) in [0, 1].
        class_names: Sequence of C class names (defaults to 11 MILK10k classes).
        threshold: Probability cutoff for threshold-based one-vs-rest metrics (default: 0.5).
        min_sensitivity: Lower sensitivity bound for partial AUC (default: 0.80).
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    num_classes = len(class_names)
    if y_prob.ndim != 2 or y_prob.shape[1] != num_classes:
        raise ValueError(f"Expected y_prob of shape (N, {num_classes}), got {y_prob.shape}")

    y_true_bin = _to_one_hot(y_true, num_classes)
    y_pred_bin = (y_prob >= threshold).astype(np.int64)

    per_class: Dict[str, Dict[str, float]] = {}
    metric_keys = (
        "auc",
        "auc_sens_gt_min",
        "average_precision",
        "accuracy",
        "sensitivity",
        "specificity",
        "dice",
        "ppv",
        "npv",
    )

    for idx, name in enumerate(class_names):
        yt = y_true_bin[:, idx]
        yp = y_prob[:, idx]
        yb = y_pred_bin[:, idx]

        if len(np.unique(yt)) < 2:
            roc_auc = float("nan")
            ap = float("nan")
        else:
            roc_auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))

        p_auc = partial_auc_above_sensitivity(yt, yp, min_sensitivity=min_sensitivity)
        thresh_metrics = _binary_threshold_metrics(yt, yb)

        per_class[name] = {
            "auc": roc_auc,
            "auc_sens_gt_min": p_auc,
            "average_precision": ap,
            **thresh_metrics,
        }

    macro_mean: Dict[str, float] = {}
    for key in metric_keys:
        vals = np.array([per_class[c][key] for c in class_names], dtype=np.float64)
        macro_mean[key] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")

    # Multiclass argmax metrics
    y_true_idx = np.argmax(y_true_bin, axis=1) if np.asarray(y_true).ndim == 2 else np.asarray(y_true, dtype=np.int64)
    y_pred_idx = np.argmax(y_prob, axis=1)

    argmax_macro_f1 = float(
        f1_score(y_true_idx, y_pred_idx, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    bal_acc = float(balanced_accuracy_score(y_true_idx, y_pred_idx))
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(num_classes)))

    return MetricReport(
        per_class=per_class,
        macro_mean=macro_mean,
        argmax_macro_f1=argmax_macro_f1,
        balanced_accuracy=bal_acc,
        confusion_matrix=cm,
    )


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = MILK10K_CLASSES,
    threshold: float = 0.5,
    min_sensitivity: float = 0.80,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: Optional[int] = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute non-parametric stratified-free bootstrap confidence intervals for summary metrics.

    Returns a dictionary mapping metric name -> (point_estimate, ci_low, ci_high)
    for all macro-averaged metrics plus 'argmax_macro_f1' and 'balanced_accuracy'.
    """
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    if n_bootstraps < 1:
        raise ValueError(f"n_bootstraps must be >= 1, got {n_bootstraps}")

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_samples = y_prob.shape[0]

    base = compute_metrics(
        y_true,
        y_prob,
        class_names=class_names,
        threshold=threshold,
        min_sensitivity=min_sensitivity,
    )
    point_estimates: Dict[str, float] = {
        **base.macro_mean,
        "argmax_macro_f1": base.argmax_macro_f1,
        "balanced_accuracy": base.balanced_accuracy,
    }

    rng = np.random.default_rng(seed)
    boot_samples: Dict[str, List[float]] = {k: [] for k in point_estimates}

    for _ in range(n_bootstraps):
        indices = rng.integers(0, n_samples, size=n_samples)
        rep = compute_metrics(
            y_true[indices],
            y_prob[indices],
            class_names=class_names,
            threshold=threshold,
            min_sensitivity=min_sensitivity,
        )
        for k, v in rep.macro_mean.items():
            boot_samples[k].append(v)
        boot_samples["argmax_macro_f1"].append(rep.argmax_macro_f1)
        boot_samples["balanced_accuracy"].append(rep.balanced_accuracy)

    alpha = (1.0 - ci) / 2.0
    results: Dict[str, Tuple[float, float, float]] = {}
    for k, pt in point_estimates.items():
        arr = np.asarray(boot_samples[k], dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            results[k] = (pt, float("nan"), float("nan"))
        else:
            low = float(np.quantile(valid, alpha))
            high = float(np.quantile(valid, 1.0 - alpha))
            results[k] = (pt, low, high)

    return results
