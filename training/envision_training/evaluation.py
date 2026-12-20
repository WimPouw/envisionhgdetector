"""Shared evaluation metrics for CNN and LightGBM models."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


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


def wim_custom_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...],
) -> float:
    """Wim's custom_accuracy on post-decoded class labels.

    Only evaluates samples where true label has motion (Gesture or Move).
    Checks whether the gesture-type prediction is correct.
    This is our clean version of the metric — see wim_custom_accuracy_raw
    for the exact TF reproduction.
    """
    nogesture_idx = labels.index("NoGesture") if "NoGesture" in labels else 0
    motion_mask = y_true != nogesture_idx
    if motion_mask.sum() == 0:
        return 0.0
    return float((y_true[motion_mask] == y_pred[motion_mask]).mean())


def wim_custom_accuracy_raw(
    y_true_hier: np.ndarray,
    y_pred_hier: np.ndarray,
) -> float:
    """Exact reproduction of Wim's TF custom_accuracy metric.

    Operates on raw hierarchical outputs [has_motion, gesture_prob_0, gesture_prob_1],
    NOT on decoded class labels. This replicates the exact logic from
    R2_Hypersearch3foldTrainingRoutinev3.py L581-595:

        1. If predicted has_motion < 0.5, zero out ALL prediction columns
        2. Threshold all values at 0.5 to get binary
        3. Compute categorical_accuracy on gesture columns only ([:, 1:])

    Note: This metric is harsher than balanced_accuracy because the 0.5
    threshold on softmax outputs can zero out both gesture probs when neither
    exceeds 0.5, causing those samples to always score 0.

    Args:
        y_true_hier: (N, 3) hierarchical true labels [has_motion, g0, g1].
        y_pred_hier: (N, 3) raw model predictions [has_motion, g0, g1].

    Returns:
        Scalar accuracy matching Wim's TF implementation.
    """
    # Step 1: Zero out predictions where motion not detected
    motion_detected = y_pred_hier[:, :1] >= 0.5  # (N, 1)
    y_pred_masked = np.where(motion_detected, y_pred_hier, 0.0)

    # Step 2: Threshold all values at 0.5 to binary
    y_pred_binary = np.where(y_pred_masked >= 0.5, 1.0, 0.0)

    # Step 3: Categorical accuracy on gesture columns only,
    # restricted to samples where ground truth has motion (has_motion=1).
    # NoGesture samples have y_true gesture cols = [0, 0]; argmax([0,0]) == argmax([0,0])
    # always, so including them inflates the score artificially.
    motion_mask = y_true_hier[:, 0] == 1
    if motion_mask.sum() == 0:
        return 0.0

    true_gesture = np.argmax(y_true_hier[motion_mask, 1:], axis=-1)
    pred_gesture = np.argmax(y_pred_binary[motion_mask, 1:], axis=-1)

    return float((true_gesture == pred_gesture).mean())


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Tuple[str, ...],
    y_true_hier: np.ndarray | None = None,
    y_pred_hier: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute all metrics for a single fold.

    Args:
        y_true: Decoded class label indices (0=NoGesture, 1=Gesture, 2=Move).
        y_pred: Decoded predicted label indices.
        labels: Class label names.
        y_true_hier: Raw hierarchical true labels (N, 3). If provided,
            computes wim_custom_accuracy_raw for apples-to-apples comparison.
        y_pred_hier: Raw hierarchical model predictions (N, 3).

    Returns a flat dict suitable for W&B logging.
    """
    pca = per_class_accuracy(y_true, y_pred, labels)
    ba = balanced_accuracy(pca)
    cr = confusion_rates(y_true, y_pred, labels)

    overall_acc = float((y_true == y_pred).mean())
    # wim_acc = wim_custom_accuracy(y_true, y_pred, labels)

    metrics: Dict[str, Any] = {
        "accuracy": overall_acc,
        "balanced_accuracy": ba,
        # "wim_custom_accuracy": wim_acc,
    }

    # If raw hierarchical outputs provided, compute Wim's exact TF metric
    # if y_true_hier is not None and y_pred_hier is not None:
    #     metrics["wim_custom_accuracy_raw"] = wim_custom_accuracy_raw(
    #         y_true_hier, y_pred_hier
    #     )

    for label, acc in pca.items():
        metrics[f"{label}_accuracy"] = acc

    metrics.update(cr)

    return metrics
