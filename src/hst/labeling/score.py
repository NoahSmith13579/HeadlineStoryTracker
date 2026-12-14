"""Build reproducible weekly candidate and story files."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from hashlib import sha1
from typing import Any

import numpy as np

from hst.blocking import find_candidates
from hst.cluster import cluster_headlines
from hst.window import parse_headline_time


def build_weekly_candidates(
    headlines: Sequence[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    *,
    k: int,
    window_hours: int,
    tau: float,
    method: str = "average",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create blocking candidates and baseline story groups for one snapshot."""
    ids = [str(row["id"]) for row in headlines]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("weekly snapshot must contain unique headline IDs")
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(ids):
        raise ValueError("embedding rows must match weekly snapshot headlines")
    if not np.isfinite(matrix).all():
        raise ValueError("headline embeddings must be finite")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise ValueError("headline embeddings must not be zero vectors")
    matrix = matrix / norms[:, None]

    timestamps: list[datetime] = []
    for row in headlines:
        timestamp = parse_headline_time(row)
        if timestamp is None:
            raise ValueError(f"headline {row['id']} has no usable timestamp")
        timestamps.append(timestamp)
    candidates = find_candidates(
        matrix,
        timestamps,
        ids,
        k=k,
        window_hours=window_hours,
    )
    if not candidates:
        raise ValueError("weekly snapshot produced no blocking candidates")

    clusters = cluster_headlines(ids, candidates, tau, method=method)
    stories = []
    for cluster in clusters:
        headline_ids = sorted(cluster)
        story_hash = sha1("|".join(headline_ids).encode("utf-8")).hexdigest()[:8]
        stories.append({
            "story_id": f"s_{story_hash}",
            "headline_ids": headline_ids,
            "ambiguous": False,
            "roundup": False,
            "reviewed": False,
        })
    return candidates, stories
