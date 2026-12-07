## en peux utilise cette fichier avec cette maniere from metrics import evaluate_predictions, bootstrap_ci, MILK10K_CLASSES

from __future__ import annotations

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

# Les 11 classes officielles du challenge MILK10k (ISIC)
MILK10K_CLASSES = [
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
]

# Métadonnées officielles enregistrées depuis la page du challenge MILK10k
CHALLENGE_BENCHMARK_INFO = {
    "partial_auc_metric": "AUC, Sens > 80%",
    "min_sensitivity": 0.80,
    "leaderboard_ranking_metric": "Mean Dice Coefficient (threshold >= 0.5)",
    "top_score": 0.716,
    "top_scorer": "Sébastien Fischman",
    "recorded_date": "2026-12-02",
}


def _partial_auc_above_min_sensitivity(
    y_true_bin: np.ndarray, y_score: np.ndarray, min_sens: float = 0.80
) -> float:
    """
    Calcule l'aire sous la courbe ROC (AUC) uniquement sur la région où
    Sensitivity (TPR) >= min_sens (80%), normalisée dans [0, 1].
    """
    if len(np.unique(y_true_bin)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true_bin, y_score)

    if tpr[0] > min_sens:
        tpr_grid = np.concatenate(([min_sens], tpr))
        fpr_grid = np.concatenate(([fpr[0]], fpr))
    else:
        idx = np.searchsorted(tpr, min_sens, side="left")
        if idx > 0 and tpr[idx] > min_sens:
            t0, t1 = tpr[idx - 1], tpr[idx]
            f0, f1 = fpr[idx - 1], fpr[idx]
            fpr_interp = f0 + (min_sens - t0) * (f1 - f0) / (t1 - t0)
            tpr_grid = np.concatenate(([min_sens], tpr[idx:]))
            fpr_grid = np.concatenate(([fpr_interp], fpr[idx:]))
        else:
            tpr_grid = tpr[idx:]
            fpr_grid = fpr[idx:]

    # Intégration de la spécificité (1 - FPR) par rapport à TPR sur [min_sens, 1.0]
    spec_grid = 1.0 - fpr_grid
    raw_area = float(auc(tpr_grid, spec_grid))
    normalized_area = raw_area / (1.0 - min_sens)
    return float(np.clip(normalized_area, 0.0, 1.0))


def compute_binary_class_metrics(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    min_sens: float = 0.80,
) -> dict[str, float]:
    """Calcule les métriques binaires One-vs-Rest pour une classe donnée."""
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred_bin = (y_prob >= threshold).astype(np.int64)

    tp = float(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    tn = float(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))
    fp = float(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = float(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total > 0 else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    if len(np.unique(y_true_bin)) < 2:
        roc_auc = float("nan")
        ap = float("nan")
        auc_sens = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true_bin, y_prob))
        ap = float(average_precision_score(y_true_bin, y_prob))
        auc_sens = _partial_auc_above_min_sensitivity(
            y_true_bin, y_prob, min_sens=min_sens
        )

    return {
        "auc": roc_auc,
        "auc_sens_80": auc_sens,
        "average_precision": ap,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "dice": dice,
        "ppv": ppv,
        "npv": npv,
    }


def _to_one_hot(y_true: np.ndarray, num_classes: int) -> np.ndarray:
    """Convertit des labels (N,) en matrice one-hot (N, C) ou valide (N, C)."""
    y_true = np.asarray(y_true)
    if y_true.ndim == 2:
        if y_true.shape[1] != num_classes:
            raise ValueError(
                f"Expected {num_classes} columns for y_true, got {y_true.shape[1]}"
            )
        return y_true.astype(np.int64)
    if y_true.ndim == 1:
        one_hot = np.zeros((len(y_true), num_classes), dtype=np.int64)
        one_hot[np.arange(len(y_true)), y_true.astype(np.int64)] = 1
        return one_hot
    raise ValueError("y_true must be 1D class indices or 2D binary/one-hot matrix.")


def evaluate_predictions(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str] | None = None,
    threshold: float = 0.5,
    min_sens: float = 0.80,
) -> dict:
    """
    Évalue les prédictions sur les 11 classes MILK10k :
    - Métriques par classe (One-vs-Rest) et moyenne macro sur les classes
    - Argmax Macro-F1, Balanced Accuracy et Confusion Matrix (11x11)
    """
    y_probs = np.asarray(y_probs, dtype=np.float64)
    if y_probs.ndim != 2:
        raise ValueError(f"y_probs must be 2D (N, C), got shape {y_probs.shape}")

    num_classes = y_probs.shape[1]
    if class_names is None:
        class_names = (
            MILK10K_CLASSES
            if num_classes == len(MILK10K_CLASSES)
            else [f"class_{i}" for i in range(num_classes)]
        )

    y_true_oh = _to_one_hot(y_true, num_classes)
    y_true_idx = np.argmax(y_true_oh, axis=1)
    y_pred_idx = np.argmax(y_probs, axis=1)

    per_class: dict[str, dict[str, float]] = {}
    metric_keys = [
        "auc",
        "auc_sens_80",
        "average_precision",
        "accuracy",
        "sensitivity",
        "specificity",
        "dice",
        "ppv",
        "npv",
    ]

    for c_idx, c_name in enumerate(class_names):
        per_class[c_name] = compute_binary_class_metrics(
            y_true_oh[:, c_idx],
            y_probs[:, c_idx],
            threshold=threshold,
            min_sens=min_sens,
        )

    macro_mean = {
        k: float(np.nanmean([per_class[c][k] for c in class_names]))
        for k in metric_keys
    }

    argmax_macro_f1 = float(
        f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)
    )
    bal_acc = float(balanced_accuracy_score(y_true_idx, y_pred_idx))
    cm = confusion_matrix(
        y_true_idx, y_pred_idx, labels=list(range(num_classes))
    )

    return {
        "per_class": per_class,
        "mean": macro_mean,
        "leaderboard_primary_dice": macro_mean["dice"],
        "argmax_macro_f1": argmax_macro_f1,
        "balanced_accuracy": bal_acc,
        "confusion_matrix": cm,
        "benchmark_info": CHALLENGE_BENCHMARK_INFO,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    threshold: float = 0.5,
    min_sens: float = 0.80,
) -> dict[str, dict[str, float]]:
    """
    Calcule les intervalles de confiance bootstrap (méthode percentile)
    pour les moyennes sur les 11 classes et les métriques globales argmax.
    """
    rng = np.random.default_rng(seed)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    n_samples, num_classes = y_probs.shape
    y_true_oh = _to_one_hot(y_true, num_classes)

    tracked_keys = [
        "auc",
        "auc_sens_80",
        "average_precision",
        "accuracy",
        "sensitivity",
        "specificity",
        "dice",
        "ppv",
        "npv",
        "argmax_macro_f1",
        "balanced_accuracy",
    ]
    samples: dict[str, list[float]] = {k: [] for k in tracked_keys}

    for _ in range(n_bootstraps):
        indices = rng.integers(0, n_samples, size=n_samples)
        res = evaluate_predictions(
            y_true_oh[indices],
            y_probs[indices],
            threshold=threshold,
            min_sens=min_sens,
        )
        for k in tracked_keys:
            if k in res["mean"]:
                samples[k].append(res["mean"][k])
            else:
                samples[k].append(res[k])

    alpha = (1.0 - ci) / 2.0
    summary: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            summary[k] = {
                "mean": float("nan"),
                "lower": float("nan"),
                "upper": float("nan"),
            }
        else:
            summary[k] = {
                "mean": float(np.mean(arr)),
                "lower": float(np.quantile(arr, alpha)),
                "upper": float(np.quantile(arr, 1.0 - alpha)),
            }
    return summary
