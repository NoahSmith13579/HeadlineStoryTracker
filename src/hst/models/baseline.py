"""Phase 2 cosine baseline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hst.eval.metrics import pair_metrics


def cosine_score(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("cosine inputs must be same-sized one-dimensional vectors")
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        raise ValueError("cosine inputs must have nonzero magnitude")
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def tune_cosine_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> tuple[float, dict[str, float | int]]:
    """Choose pair F1-maximizing threshold on a held-out validation split."""
    labels = [int(value) for value in y_true]
    scores = [float(value) for value in y_score]
    if len(labels) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    if not labels:
        raise ValueError("threshold tuning requires at least one pair")
    candidates = sorted(set([0.0, 1.0, *scores]))
    best_threshold = candidates[0]
    best = pair_metrics(labels, scores, threshold=best_threshold)
    for threshold in candidates:
        result = pair_metrics(labels, scores, threshold=threshold)
        if result["f1"] > best["f1"] or (
            result["f1"] == best["f1"] and threshold < best_threshold
        ):
            best_threshold = threshold
            best = result
    return best_threshold, best
