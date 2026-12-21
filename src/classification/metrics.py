"""NumPy-only multiclass evaluation used by training and reports."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion_matrix: np.ndarray
    accuracy: float
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    macro_precision: float
    macro_recall: float
    macro_f1: float


def classification_metrics(
    truth: Sequence[int] | np.ndarray,
    predicted: Sequence[int] | np.ndarray,
    class_count: int,
) -> ClassificationMetrics:
    """Compute accuracy and per-class/macro precision, recall and F1."""
    if isinstance(class_count, bool) or not isinstance(class_count, (int, np.integer)):
        raise TypeError("class_count must be an integer")
    if class_count < 2:
        raise ValueError("class_count must be at least two")
    actual = np.asarray(truth)
    guesses = np.asarray(predicted)
    if actual.ndim != 1 or guesses.ndim != 1 or actual.size != guesses.size:
        raise ValueError("truth and predicted must be aligned 1-D arrays")
    if not actual.size:
        raise ValueError("metrics require at least one sample")
    if actual.dtype.kind not in "iu" or guesses.dtype.kind not in "iu":
        raise TypeError("labels must be integers")
    if (actual < 0).any() or (actual >= class_count).any():
        raise ValueError("truth contains an unknown class index")
    if (guesses < 0).any() or (guesses >= class_count).any():
        raise ValueError("predicted contains an unknown class index")

    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (actual, guesses), 1)
    correct = np.diag(matrix).astype(float)
    predicted_count = matrix.sum(axis=0)
    actual_count = matrix.sum(axis=1)
    precision = np.divide(correct, predicted_count, out=np.zeros_like(correct), where=predicted_count != 0)
    recall = np.divide(correct, actual_count, out=np.zeros_like(correct), where=actual_count != 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(correct), where=denominator != 0)
    return ClassificationMetrics(
        matrix,
        float(correct.sum() / actual.size),
        precision,
        recall,
        f1,
        float(precision.mean()),
        float(recall.mean()),
        float(f1.mean()),
    )
