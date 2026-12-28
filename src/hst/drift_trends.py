"""Weekly trend lines for the live pipeline's unsupervised drift signals.

Each hourly cluster run records per-run signals in ``state/health_history.jsonl``. This module
adds the two signals that need extra state (out-of-vocabulary rate against the gold training
vocabulary, and the window's mean embedding), keeps one running-sum centroid per ISO week in
``state/drift_centroids.json``, and rebuilds ``state/drift_weekly.json``: one row per ISO week
with the mean of each signal and the cosine between consecutive weekly centroids.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

SIGNALS = (
    "mean_top_neighbor_cosine",
    "singleton_rate",
    "mean_cluster_size",
    "out_of_vocabulary_rate",
)
CENTROID_WEEKS_KEPT = 10


def iso_week_of(timestamp: str) -> str:
    year, week, _ = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).isocalendar()
    return f"{year}-W{week:02d}"


def tokens(title: str) -> set[str]:
    return {token.casefold() for token in str(title).split()}


def gold_training_vocabulary(
    snapshot_path: str | Path,
    stories_path: str | Path,
    splits_path: str | Path,
) -> set[str]:
    """Tokens of gold-snapshot headlines in training stories (as ``eval drift`` uses)."""
    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    train_story_ids = set(splits["group"]["train_story_ids"])
    training_ids = set()
    for line in Path(stories_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            story = json.loads(line)
            if story["story_id"] in train_story_ids:
                training_ids.update(story["headline_ids"])
    vocabulary: set[str] = set()
    for line in Path(snapshot_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"] in training_ids:
                vocabulary |= tokens(row["title_clean"])
    return vocabulary


def out_of_vocabulary_rate(titles: Iterable[str], vocabulary: set[str]) -> float | None:
    unique: set[str] = set()
    for title in titles:
        unique |= tokens(title)
    if not unique or not vocabulary:
        return None
    return sum(token not in vocabulary for token in unique) / len(unique)


def window_centroid(embeddings: np.ndarray) -> list[float] | None:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or not len(matrix) or not np.isfinite(matrix).all():
        return None
    return matrix.mean(axis=0).tolist()


def add_weekly_centroid(
    state_dir: Path,
    generated_at: str,
    centroid: Sequence[float],
) -> dict[str, Any]:
    """Fold one run's window centroid into its ISO week's running sum; keep recent weeks.

    A repeat of the same run (same ``generated_at``, e.g. a re-run cluster stage) is ignored.
    """
    path = state_dir / "drift_centroids.json"
    centroids = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    week = iso_week_of(generated_at)
    entry = centroids.get(week)
    vector = np.asarray(centroid, dtype=np.float64)
    if entry is not None and entry.get("last_generated_at") == generated_at:
        return centroids
    if entry is None or len(entry["sum"]) != len(vector):
        centroids[week] = {"sum": vector.tolist(), "count": 1, "last_generated_at": generated_at}
    else:
        centroids[week] = {
            "sum": (np.asarray(entry["sum"], dtype=np.float64) + vector).tolist(),
            "count": int(entry["count"]) + 1,
            "last_generated_at": generated_at,
        }
    centroids = {key: centroids[key] for key in sorted(centroids)[-CENTROID_WEEKS_KEPT:]}
    # Rewritten hourly on the data branch: six decimals keep each write small.
    centroids[week]["sum"] = [round(value, 6) for value in centroids[week]["sum"]]
    path.write_text(json.dumps(centroids) + "\n", encoding="utf-8")
    return centroids


def _cosine(first: Sequence[float], second: Sequence[float]) -> float | None:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else None


def weekly_drift_trends(
    history_rows: Iterable[dict[str, Any]],
    centroids: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row per ISO week: mean of each per-run signal and the weekly centroid shift."""
    by_week: dict[str, list[dict[str, Any]]] = {}
    for row in history_rows:
        signals = row.get("drift_signals")
        if not isinstance(signals, dict) or not row.get("generated_at"):
            continue
        by_week.setdefault(iso_week_of(str(row["generated_at"])), []).append(signals)
    weeks = sorted(set(by_week) | set(centroids))
    trends = []
    previous_centroid = None
    for week in weeks:
        runs = by_week.get(week, [])
        row: dict[str, Any] = {"week": week, "n_runs": len(runs)}
        for signal in SIGNALS:
            values = [
                float(run[signal])
                for run in runs
                if isinstance(run.get(signal), (int, float)) and math.isfinite(run[signal])
            ]
            row[signal] = sum(values) / len(values) if values else None
        entry = centroids.get(week)
        centroid = (
            (np.asarray(entry["sum"], dtype=np.float64) / int(entry["count"])).tolist()
            if entry and int(entry["count"]) > 0
            else None
        )
        row["centroid_cosine_to_previous_week"] = (
            _cosine(previous_centroid, centroid)
            if centroid is not None and previous_centroid is not None
            else None
        )
        if centroid is not None:
            previous_centroid = centroid
        trends.append(row)
    return trends


def update_drift_trends(
    data_dir: str | Path,
    *,
    generated_at: str,
    centroid: Sequence[float] | None,
) -> list[dict[str, Any]]:
    """Record this run's centroid and rebuild ``state/drift_weekly.json``."""
    state_dir = Path(data_dir) / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    centroid_path = state_dir / "drift_centroids.json"
    if centroid is not None:
        centroids = add_weekly_centroid(state_dir, generated_at, centroid)
    elif centroid_path.exists():
        centroids = json.loads(centroid_path.read_text(encoding="utf-8"))
    else:
        centroids = {}
    history_path = state_dir / "health_history.jsonl"
    rows = []
    if history_path.exists():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    trends = weekly_drift_trends(rows, centroids)
    (state_dir / "drift_weekly.json").write_text(
        json.dumps(trends, indent=2) + "\n",
        encoding="utf-8",
    )
    return trends
