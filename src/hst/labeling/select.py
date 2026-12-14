"""Active-learning pair selection for weekly labeling."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from math import isfinite
from typing import Any

from hst.config import SEED
from hst.schemas import make_pair_id


def select_active_pairs(
    candidate_pairs: Iterable[dict[str, Any]],
    scores: Iterable[float],
    *,
    exclude_pair_ids: Iterable[str] = (),
    story_by_headline: dict[str, str] | None = None,
    uncertainty_count: int = 50,
    random_count: int = 20,
    max_per_story: int = 3,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Select uniform random audits and story-capped uncertainty pairs."""
    if uncertainty_count < 0 or random_count < 0:
        raise ValueError("selection counts must be non-negative")
    if max_per_story < 1:
        raise ValueError("max_per_story must be positive")
    rows = list(candidate_pairs)
    score_list = list(scores)
    if len(rows) != len(score_list):
        raise ValueError("candidate_pairs and scores must have the same length")
    if len({make_pair_id(row["a_id"], row["b_id"]) for row in rows}) != len(rows):
        raise ValueError("candidate pairs contain duplicate pair IDs")
    probabilities = [float(score) for score in score_list]
    if any(not isfinite(score) or score < 0.0 or score > 1.0 for score in probabilities):
        raise ValueError("scores must be finite probabilities between zero and one")
    excluded = set(exclude_pair_ids)

    rng = random.Random(seed)
    indexed = [
        (row, score)
        for row, score in zip(rows, probabilities, strict=True)
        if make_pair_id(row["a_id"], row["b_id"]) not in excluded
    ]
    selected: dict[str, dict[str, Any]] = {}
    per_story: defaultdict[str, int] = defaultdict(int)

    def stories_for_pair(row: dict[str, Any]) -> set[str]:
        assignments = story_by_headline or {}
        return {
            assignments.get(row["a_id"], f"unassigned:{row['a_id']}"),
            assignments.get(row["b_id"], f"unassigned:{row['b_id']}"),
        }

    for row, score in rng.sample(indexed, min(random_count, len(indexed))):
        pair_id = make_pair_id(row["a_id"], row["b_id"])
        selected[pair_id] = {
            "pair_id": pair_id,
            "a_id": row["a_id"],
            "b_id": row["b_id"],
            "score": float(score),
            "sampling": "random",
        }

    uncertain_order = sorted(
        (
            item for item in indexed
            if make_pair_id(item[0]["a_id"], item[0]["b_id"]) not in selected
        ),
        key=lambda item: (
            abs(float(item[1]) - 0.5),
            item[0]["a_id"],
            item[0]["b_id"],
        ),
    )
    uncertain_selected = 0
    for row, score in uncertain_order:
        if uncertain_selected >= uncertainty_count:
            break
        pair_id = make_pair_id(row["a_id"], row["b_id"])
        pair_stories = stories_for_pair(row)
        if any(per_story[story] >= max_per_story for story in pair_stories):
            continue
        selected[pair_id] = {
            "pair_id": pair_id,
            "a_id": row["a_id"],
            "b_id": row["b_id"],
            "score": float(score),
            "sampling": "uncertain",
        }
        for story in pair_stories:
            per_story[story] += 1
        uncertain_selected += 1

    return sorted(
        selected.values(),
        key=lambda row: (row["sampling"] != "uncertain", row["pair_id"]),
    )


select_learning_pairs = select_active_pairs
