"""Shared metric-file updates and blocking-recall reporting."""

from __future__ import annotations

import json
import random
from itertools import combinations
from pathlib import Path
from typing import Any

from hst.config import SEED
from hst.schemas import BlockingCandidate, MetricsFile, StoryLabel, make_pair_id

METRIC_KEYS = (
    "agreement",
    "blocking_recall",
    "pair_level",
    "cluster_level",
    "calibration",
    "ablations",
    "learning_curve",
    "drift",
    "live_audit",
)


def blocking_recall_metrics(
    stories: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    candidate_ids = {
        make_pair_id(candidate.a_id, candidate.b_id)
        for candidate in (
            BlockingCandidate.model_validate(raw_candidate)
            for raw_candidate in candidates
        )
    }
    per_story: list[tuple[int, int]] = []
    for raw_story in stories:
        story = StoryLabel.model_validate(raw_story)
        if story.ambiguous or story.roundup:
            continue
        pairs = list(combinations(sorted(story.headline_ids), 2))
        if pairs:
            hits = sum(make_pair_id(a_id, b_id) in candidate_ids for a_id, b_id in pairs)
            per_story.append((hits, len(pairs)))
    total_hits = sum(hits for hits, _ in per_story)
    total_pairs = sum(total for _, total in per_story)
    if not total_pairs:
        raise ValueError("blocking recall requires at least one non-ambiguous gold story pair")

    rng = random.Random(seed)
    recalls = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(per_story) for _ in per_story]
        sample_total = sum(total for _, total in sample)
        if sample_total:
            recalls.append(sum(hits for hits, _ in sample) / sample_total)
    return {
        "value": total_hits / total_pairs,
        "ci_95": _percentile_interval(recalls),
        "n": total_pairs,
        "n_stories": len(per_story),
        "model_version": "cosine-blocking-v1",
    }


def update_metrics_file(path: str | Path, block: str, result: dict[str, Any]) -> None:
    if block not in METRIC_KEYS:
        raise ValueError(f"unknown metrics block: {block}")
    destination = Path(path)
    if destination.exists():
        metrics = json.loads(destination.read_text(encoding="utf-8"))
    else:
        metrics = {key: None for key in METRIC_KEYS}
    if not isinstance(metrics, dict):
        raise ValueError("metrics file must contain a JSON object")
    metrics.setdefault("agreement", None)
    for key in METRIC_KEYS:
        metrics.setdefault(key, None)
    metrics[block] = result
    validated = MetricsFile.model_validate(metrics)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        validated.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def _percentile_interval(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("bootstrap produced no valid samples")
    ordered = sorted(values)
    return [
        _linear_percentile(ordered, 0.025),
        _linear_percentile(ordered, 0.975),
    ]


def _linear_percentile(ordered: list[float], percentile: float) -> float:
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
