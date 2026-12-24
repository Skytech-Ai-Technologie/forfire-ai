"""Scene classification metrics with bootstrap confidence intervals."""
from __future__ import annotations

import math
import random
from collections import Counter

from ..data.conversations import SCENE_LABELS

LABELS = list(SCENE_LABELS)
INVALID = "invalid"   # assigned when the model's output cannot be parsed


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[list[int]]:
    """Counts of (truth, prediction) pairs. A prediction outside ``labels`` only
    lands in the matrix when ``labels`` includes a column for it (e.g. INVALID)."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for truth, predicted in zip(y_true, y_pred):
        if truth in index and predicted in index:
            matrix[index[truth]][index[predicted]] += 1
    return matrix


def per_class_metrics(matrix: list[list[int]], labels: list[str]) -> dict:
    """Per-class precision/recall/F1 from a square confusion matrix.

    ``matrix`` may have one extra trailing column (INVALID) for predictions
    that could not be parsed: those count as false negatives for the true
    class but as false positives for no class.
    """
    result = {}
    size = len(labels)
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(size)) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[label] = {
            "support": sum(matrix[i]), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    return result


def accuracy(matrix: list[list[int]]) -> float:
    total = sum(sum(row) for row in matrix)
    return sum(matrix[i][i] for i in range(len(matrix))) / total if total else 0.0


def binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    """Precision, recall, specificity and false-positive rate of one binary flag."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "specificity": specificity,
        "false_positive_rate": 1 - specificity,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def flag_counts(y_true: list[bool | None], y_pred: list[bool | None]) -> dict:
    """Confusion counts of a fire/smoke flag.

    An unparseable prediction has no flag and is treated as "not detected":
    a missed detection where the flag should be positive, and no alarm where
    it should be negative. This is the operational reading (a broken output
    raises no alarm) and it is never counted as a correct positive.
    """
    tp = fp = tn = fn = 0
    for truth, predicted in zip(y_true, y_pred):
        decision = False if predicted is None else bool(predicted)
        if truth is None:
            continue
        if truth and decision:
            tp += 1
        elif truth and not decision:
            fn += 1
        elif not truth and decision:
            fp += 1
        else:
            tn += 1
    return binary_metrics(tp, fp, tn, fn)


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    labels = LABELS + [INVALID]
    matrix = confusion_matrix(y_true, y_pred, labels)
    per_class = per_class_metrics(matrix, LABELS)   # INVALID column counts as misses
    return {
        "n": sum(sum(row) for row in matrix),
        "labels": LABELS,
        "confusion_matrix_rows_truth_cols_pred": matrix,
        "confusion_matrix_labels": labels,
        "accuracy": accuracy(matrix),
        "per_class": per_class,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class),
        "invalid_predictions": sum(row[-1] for row in matrix),
    }


def _resample_indices(size: int, rng: random.Random) -> list[int]:
    return [rng.randrange(size) for _ in range(size)]


def bootstrap_scene_ci(y_true: list[str], y_pred: list[str], resamples: int = 1000, seed: int = 3407) -> dict:
    """Percentile 95% confidence intervals for accuracy, macro-F1 and per-class recall."""
    rng = random.Random(seed)
    size = len(y_true)
    keys = ["accuracy", "macro_f1"] + [f"recall_{label}" for label in LABELS]
    samples: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(resamples):
        indices = _resample_indices(size, rng)
        metrics = classification_metrics([y_true[i] for i in indices], [y_pred[i] for i in indices])
        samples["accuracy"].append(metrics["accuracy"])
        samples["macro_f1"].append(metrics["macro_f1"])
        for label in LABELS:
            samples[f"recall_{label}"].append(metrics["per_class"][label]["recall"])
    return {
        key: {"low": _percentile(values, 2.5), "high": _percentile(values, 97.5)}
        for key, values in samples.items()
    } | {"resamples": resamples, "seed": seed}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction / 100 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] if lower == upper else ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def binary_ci(y_true: list[bool | None], y_pred: list[bool | None], resamples: int = 1000, seed: int = 3407) -> dict:
    """Percentile 95% confidence intervals for recall and false-positive rate of a flag."""
    rng = random.Random(seed)
    size = len(y_true)
    recalls, fprs = [], []
    for _ in range(resamples):
        indices = _resample_indices(size, rng)
        m = flag_counts([y_true[i] for i in indices], [y_pred[i] for i in indices])
        recalls.append(m["recall"])
        fprs.append(m["false_positive_rate"])
    return {
        "recall": {"low": _percentile(recalls, 2.5), "high": _percentile(recalls, 97.5)},
        "false_positive_rate": {"low": _percentile(fprs, 2.5), "high": _percentile(fprs, 97.5)},
        "resamples": resamples, "seed": seed,
    }
