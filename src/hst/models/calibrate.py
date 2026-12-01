"""Upgrade-safe isotonic calibration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


class Calibrator:
    def __init__(self, thresholds: Sequence[float], probabilities: Sequence[float]) -> None:
        thresholds_array = np.asarray(thresholds, dtype=np.float64)
        probabilities_array = np.asarray(probabilities, dtype=np.float64)
        if thresholds_array.ndim != 1 or thresholds_array.shape != probabilities_array.shape:
            raise ValueError("calibrator thresholds and probabilities must be equal-length vectors")
        if not len(thresholds_array):
            raise ValueError("calibrator thresholds must not be empty")
        if not np.isfinite(thresholds_array).all() or not np.isfinite(probabilities_array).all():
            raise ValueError("calibrator values must be finite")
        if len(thresholds_array) > 1 and not np.all(np.diff(thresholds_array) > 0):
            raise ValueError("calibrator thresholds must be strictly increasing")
        if np.any((probabilities_array < 0) | (probabilities_array > 1)):
            raise ValueError("calibrator probabilities must be between zero and one")
        if len(probabilities_array) > 1 and np.any(np.diff(probabilities_array) < 0):
            raise ValueError("calibrator probabilities must be nondecreasing")
        self.thresholds = thresholds_array.tolist()
        self.probabilities = probabilities_array.tolist()

    def predict(self, scores: Sequence[float]) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("calibrator scores must be finite")
        calibrated = np.interp(
            np.clip(values, 0.0, 1.0),
            np.asarray(self.thresholds),
            np.asarray(self.probabilities),
            left=self.probabilities[0] if self.probabilities else 0.0,
            right=self.probabilities[-1] if self.probabilities else 1.0,
        )
        return np.clip(calibrated, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {"thresholds": self.thresholds, "probabilities": self.probabilities}

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def fit_calibrator(y_true: Sequence[int], y_score: Sequence[float]) -> Calibrator:
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("labels and scores must be one-dimensional and the same length")
    if len(labels) < 2:
        raise ValueError("calibrator requires at least two pairs")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("calibrator labels must be binary")
    if not np.isfinite(scores).all():
        raise ValueError("calibrator scores must be finite")
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(np.clip(scores, 0.0, 1.0), labels)
    return Calibrator(
        isotonic.X_thresholds_.tolist(),
        np.clip(isotonic.y_thresholds_, 0.0, 1.0).tolist(),
    )


def load_calibrator(path: str | Path) -> Calibrator:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("calibrator JSON must contain an object")
    return Calibrator(payload["thresholds"], payload["probabilities"])


def save_calibrator(calibrator: Calibrator, path: str | Path) -> None:
    calibrator.save(path)


def reliability_diagram(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    labels = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels and scores must be equal-length vectors")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        mask = (scores >= low) & (scores < high if high < 1.0 else scores <= high)
        if mask.any():
            mean_score = float(scores[mask].mean())
            observed = float(labels[mask].mean())
            count = int(mask.sum())
            rows.append({
                "lower": float(low),
                "upper": float(high),
                "mean_predicted": mean_score,
                "observed_frequency": observed,
                "n": count,
            })
            ece += count / len(labels) * abs(observed - mean_score)
    return {"bins": rows, "ece": float(ece), "n_bins": n_bins}
