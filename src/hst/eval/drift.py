"""Weekly drift and unsupervised drift-signal reporting."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from hst.config import SEED


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> list[float]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    rows = [float(value) for value in values]
    if not rows:
        raise ValueError("bootstrap requires at least one value")
    rng = random.Random(seed)
    estimates = [
        sum(rng.choice(rows) for _ in rows) / len(rows)
        for _ in range(n_bootstrap)
    ]
    estimates.sort()
    lo = estimates[max(0, math.floor(0.025 * (n_bootstrap - 1)))]
    hi = estimates[min(n_bootstrap - 1, math.ceil(0.975 * (n_bootstrap - 1)))]
    return [float(lo), float(hi)]


def _drift_percentile_ci(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("bootstrap produced no valid samples")
    ordered = sorted(values)
    lo = ordered[max(0, math.floor(0.025 * (len(ordered) - 1)))]
    hi = ordered[min(len(ordered) - 1, math.ceil(0.975 * (len(ordered) - 1)))]
    return [float(lo), float(hi)]


def iso_week(timestamp: str | datetime) -> str:
    value = (
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if isinstance(timestamp, str)
        else timestamp
    )
    year, week, _ = value.isocalendar()
    return f"{year}-W{week:02d}"


def unsupervised_drift_signals(
    headline_rows: Sequence[dict[str, Any]],
    *,
    training_vocabulary: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize per-week drift signals from headline and embedding records."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in headline_rows:
        timestamp = row.get("published_at") or row.get("first_seen_at")
        if timestamp:
            grouped.setdefault(iso_week(str(timestamp)), []).append(row)
    by_week = {}
    training_tokens = training_vocabulary or set()
    previous_centroid: np.ndarray | None = None
    for week in sorted(grouped):
        rows = grouped[week]
        embeddings = [
            np.asarray(row["embedding"], dtype=np.float64)
            for row in rows
            if isinstance(row.get("embedding"), list)
        ]
        centroid = (
            np.mean(np.vstack(embeddings), axis=0).tolist()
            if embeddings
            else None
        )
        tokens = [
            token
            for row in rows
            for token in str(row.get("title_clean") or "").lower().split()
        ]
        unique_tokens = set(tokens)
        oov_rate = (
            sum(token not in training_tokens for token in unique_tokens) / len(unique_tokens)
            if training_tokens and unique_tokens
            else None
        )
        cosines = [
            float(row["top_neighbor_cosine"])
            for row in rows
            if isinstance(row.get("top_neighbor_cosine"), (int, float))
        ]
        centroid_shift = None
        if centroid is not None and previous_centroid is not None:
            current = np.asarray(centroid, dtype=np.float64)
            denominator = float(np.linalg.norm(previous_centroid) * np.linalg.norm(current))
            centroid_shift = (
                float(np.dot(previous_centroid, current) / denominator)
                if denominator
                else None
            )
        by_week[week] = {
            "n_headlines": len(rows),
            "mean_top_neighbor_cosine": float(np.mean(cosines)) if cosines else None,
            "singleton_rate": (
                float(np.mean([bool(row.get("singleton", False)) for row in rows]))
                if any("singleton" in row for row in rows)
                else None
            ),
            "mean_cluster_size": (
                float(np.mean([
                    row["cluster_size"]
                    for row in rows
                    if isinstance(row.get("cluster_size"), (int, float))
                ]))
                if any(
                    isinstance(row.get("cluster_size"), (int, float))
                    for row in rows
                )
                else None
            ),
            "centroid": centroid,
            "centroid_shift_cosine": centroid_shift,
            "out_of_vocabulary_rate": oov_rate,
        }
        if centroid is not None:
            previous_centroid = np.asarray(centroid, dtype=np.float64)
    return by_week


def drift_metrics(
    pair_scores_by_week: dict[str, Sequence[float]],
    labels_by_week: dict[str, Sequence[int]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute per-week PR-AUC-style performance with story-safe intervals supplied outside."""
    from sklearn.metrics import average_precision_score

    if set(pair_scores_by_week) != set(labels_by_week):
        raise ValueError("scores and labels must have the same weeks")
    weeks = {}
    for week in sorted(pair_scores_by_week):
        scores = np.asarray(pair_scores_by_week[week], dtype=np.float64)
        labels = np.asarray(labels_by_week[week], dtype=np.int64)
        if len(scores) != len(labels) or len(scores) == 0:
            raise ValueError("each week needs matching non-empty scores and labels")
        if len(np.unique(labels)) < 2:
            raise ValueError("each drift week needs positive and negative labels")
        value = float(average_precision_score(labels, scores))
        rng = random.Random(seed + len(weeks))
        estimates = []
        for _ in range(n_bootstrap):
            indices = [rng.randrange(len(labels)) for _ in labels]
            boot_labels = labels[indices]
            boot_scores = scores[indices]
            if len(np.unique(boot_labels)) == 2:
                estimates.append(float(average_precision_score(boot_labels, boot_scores)))
        weeks[week] = {
            "value": value,
            "ci_95": _drift_percentile_ci(estimates),
            "n": len(labels),
            "model_version": "drift-v1",
        }
    return {
        "weeks": weeks,
        "model_version": "drift-v1",
        "n": sum(len(rows) for rows in labels_by_week.values()),
        "ci_95": [0.0, 1.0],
    }
