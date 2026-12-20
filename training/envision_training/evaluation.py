"""Shared evaluation metrics for CNN and LightGBM models."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from envisionhgdetector.state import Labels


def balanced_accuracy(
    per_class_accuracies: Dict[str, float],
) -> float:
    """Compute balanced accuracy (mean of per-class accuracies)."""
    if not per_class_accuracies:
        return 0.0
    return float(np.mean(list(per_class_accuracies.values())))


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...],
) -> Dict[str, float]:
    """Compute accuracy for each class.

    Args:
        y_true: True label indices.
        y_pred: Predicted label indices.
        labels: Class label names.

    Returns:
        Dict mapping label → accuracy.
    """
    result: Dict[str, float] = {}
    for idx, label in enumerate(labels):
        mask = y_true == idx
        if mask.sum() == 0:
            result[label] = 0.0
        else:
            result[label] = float((y_pred[mask] == idx).mean())
    return result


def confusion_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Compute confusion matrix as raw counts.

    Returns:
        (n_classes, n_classes) array where [i, j] = count of true=i, pred=j.
    """
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def confusion_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...],
) -> Dict[str, float]:
    """Compute inter-class confusion rates.

    Returns dict with keys like 'NoGesture_to_Gesture' → rate.
    """
    n_classes = len(labels)
    cm = confusion_counts(y_true, y_pred, n_classes)
    rates: Dict[str, float] = {}

    for i, true_label in enumerate(labels):
        row_total = cm[i].sum()
        if row_total == 0:
            continue
        for j, pred_label in enumerate(labels):
            if i != j:
                key = f"{true_label}_to_{pred_label}"
                rates[key] = float(cm[i, j] / row_total)

    return rates


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...],
) -> Dict[str, Any]:
    """Compute all metrics for a single fold.

    Args:
        y_true: True label indices.
        y_pred: Predicted label indices.
        labels: Class label names. An index is a position in this list, so the order matters:
            a wrong order gives the metrics of one class the name of the other.

    Returns a flat dict suitable for W&B logging.
    """
    pca = per_class_accuracy(y_true, y_pred, labels)
    metrics: Dict[str, Any] = {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": balanced_accuracy(pca),
    }
    for label, acc in pca.items():
        metrics[f"{label}_accuracy"] = acc

    metrics.update(confusion_rates(y_true, y_pred, labels))

    return metrics


def evaluate_windows(is_gesture: np.ndarray, probabilities: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Compute all metrics from the gesture probability of every window.

    roc_auc does not depend on the threshold: it is the chance that a random Gesture window has a
    higher probability than a random NoGesture window.
    """
    metrics = compute_fold_metrics(
        is_gesture.astype(int), (probabilities >= threshold).astype(int), (Labels.NOGESTURE, Labels.GESTURE)
    )
    metrics["roc_auc"] = float(roc_auc_score(is_gesture, probabilities))
    return metrics
