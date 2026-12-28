"""Weekly drift and unsupervised drift-signal reporting."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from hst.config import SEED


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


def enrich_drift_headlines(
    headline_rows: Sequence[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    story_by_headline: dict[str, str],
) -> list[dict[str, Any]]:
    """Attach weekly nearest-neighbor and cluster signals to headline rows."""
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) != len(headline_rows):
        raise ValueError("embeddings must have one vector per headline")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings must contain only finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise ValueError("embeddings must not contain zero vectors")
    matrix = matrix / norms[:, None]
    by_week: dict[str, list[int]] = {}
    for index, row in enumerate(headline_rows):
        timestamp = row.get("published_at") or row.get("first_seen_at")
        if timestamp:
            by_week.setdefault(iso_week(str(timestamp)), []).append(index)

    enriched = [dict(row) for row in headline_rows]
    for indices in by_week.values():
        weekly_vectors = matrix[indices]
        similarities = weekly_vectors @ weekly_vectors.T
        if len(indices) > 1:
            np.fill_diagonal(similarities, -np.inf)
            nearest = np.max(similarities, axis=1)
        else:
            nearest = np.asarray([np.nan])
        cluster_ids = [
            story_by_headline.get(
                str(headline_rows[index]["id"]),
                f"unassigned:{headline_rows[index]['id']}",
            )
            for index in indices
        ]
        cluster_sizes = Counter(cluster_ids)
        for position, row_index in enumerate(indices):
            cluster_size = cluster_sizes[cluster_ids[position]]
            enriched[row_index]["top_neighbor_cosine"] = (
                float(nearest[position]) if np.isfinite(nearest[position]) else None
            )
            enriched[row_index]["cluster_size"] = cluster_size
            enriched[row_index]["singleton"] = cluster_size == 1
            enriched[row_index]["embedding"] = matrix[row_index].tolist()
    return enriched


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
            "centroid_cosine_to_previous_week": centroid_shift,
            "out_of_vocabulary_rate": oov_rate,
        }
        if centroid is not None:
            previous_centroid = np.asarray(centroid, dtype=np.float64)
    return by_week


def drift_metrics(
    pair_scores_by_week: dict[str, Sequence[float]],
    labels_by_week: dict[str, Sequence[int]],
    story_pairs_by_week: dict[str, Sequence[tuple[str, str]]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
    model_version: str = "drift-v1",
) -> dict[str, Any]:
    """Compute weekly PR-AUC with story-level bootstrap intervals."""
    from sklearn.metrics import average_precision_score

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if (
        set(pair_scores_by_week) != set(labels_by_week)
        or set(pair_scores_by_week) != set(story_pairs_by_week)
    ):
        raise ValueError("scores, labels, and story pairs must have the same weeks")
    weeks = {}
    for week in sorted(pair_scores_by_week):
        scores = np.asarray(pair_scores_by_week[week], dtype=np.float64)
        labels = np.asarray(labels_by_week[week], dtype=np.int64)
        story_pairs = list(story_pairs_by_week[week])
        if len(scores) != len(labels) or len(scores) != len(story_pairs) or len(scores) == 0:
            raise ValueError("each week needs matching non-empty scores, labels, and story pairs")
        if len(np.unique(labels)) < 2:
            raise ValueError("each drift week needs positive and negative labels")
        value = float(average_precision_score(labels, scores))
        story_ids = sorted({story for pair in story_pairs for story in pair})
        if len(story_ids) < 2:
            raise ValueError("story bootstrap requires at least two stories per week")
        rng = random.Random(seed + len(weeks))
        estimates = []
        for _ in range(n_bootstrap):
            sampled = [rng.choice(story_ids) for _ in story_ids]
            multiplicity = Counter(sampled)
            weights = np.asarray([
                multiplicity[first] * (
                    multiplicity[second] if second != first else 1
                )
                for first, second in story_pairs
            ], dtype=np.float64)
            included = weights > 0
            boot_labels = labels[included]
            if len(np.unique(boot_labels)) == 2:
                estimates.append(float(average_precision_score(
                    boot_labels,
                    scores[included],
                    sample_weight=weights[included],
                )))
        weeks[week] = {
            "value": value,
            "ci_95": _drift_percentile_ci(estimates),
            "n": len(labels),
            "n_stories": len(story_ids),
            "model_version": model_version,
        }
    return {
        "weeks": weeks,
        "model_version": model_version,
        "n": sum(len(rows) for rows in labels_by_week.values()),
        "interval_method": "story_bootstrap",
    }


def paired_average_precision_difference(
    comparison_scores: Sequence[float],
    reference_scores: Sequence[float],
    labels: Sequence[int],
    story_pairs: Sequence[tuple[str, str]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """PR-AUC of comparison minus reference on the same pairs, with a paired story bootstrap.

    Both models are scored on identical resamples (the same weighting as ``drift_metrics``),
    so the interval reflects the difference itself rather than two independent intervals.
    """
    from sklearn.metrics import average_precision_score

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    comparison = np.asarray(comparison_scores, dtype=np.float64)
    reference = np.asarray(reference_scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    pairs = list(story_pairs)
    if not (len(comparison) == len(reference) == len(label_array) == len(pairs)) or not pairs:
        raise ValueError("scores, labels, and story pairs must align and be non-empty")
    if len(np.unique(label_array)) < 2:
        raise ValueError("a paired AP difference needs positive and negative labels")
    story_ids = sorted({story for pair in pairs for story in pair})
    if len(story_ids) < 2:
        raise ValueError("story bootstrap requires at least two stories")
    observed = float(
        average_precision_score(label_array, comparison)
        - average_precision_score(label_array, reference)
    )
    rng = random.Random(seed)
    differences = []
    for _ in range(n_bootstrap):
        multiplicity = Counter(rng.choice(story_ids) for _ in story_ids)
        weights = np.asarray([
            multiplicity[first] * (multiplicity[second] if second != first else 1)
            for first, second in pairs
        ], dtype=np.float64)
        included = weights > 0
        boot_labels = label_array[included]
        if len(np.unique(boot_labels)) < 2:
            continue
        boot_weights = weights[included]
        differences.append(float(
            average_precision_score(boot_labels, comparison[included], sample_weight=boot_weights)
            - average_precision_score(boot_labels, reference[included], sample_weight=boot_weights)
        ))
    return {
        "average_precision_difference": observed,
        "ci_95": _drift_percentile_ci(differences),
        "n": len(pairs),
        "n_stories": len(story_ids),
        "n_bootstrap_valid": len(differences),
        "interval_method": "paired_story_bootstrap",
    }
