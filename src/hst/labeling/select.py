"""Active-learning pair selection for weekly labeling."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from hst.config import SEED
from hst.schemas import make_pair_id


def select_active_pairs(
    candidate_pairs: Iterable[dict[str, Any]],
    scores: Iterable[float],
    *,
    story_by_headline: dict[str, str] | None = None,
    uncertainty_count: int = 50,
    random_count: int = 20,
    max_per_story: int = 3,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Select uncertainty and random pairs for the weekly pair-labeling queue."""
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

    rng = random.Random(seed)
    indexed = list(zip(rows, score_list, strict=True))
    selected: dict[str, dict[str, Any]] = {}
    per_story: defaultdict[str, int] = defaultdict(int)

    def story_key(row: dict[str, Any]) -> str:
        if story_by_headline:
            a_story = story_by_headline.get(row["a_id"], "")
            b_story = story_by_headline.get(row["b_id"], "")
            if a_story and b_story:
                return a_story if a_story == b_story else f"{a_story}|{b_story}"
        return "__unknown__"

    uncertain_order = sorted(
        indexed,
        key=lambda item: (
            abs(float(item[1]) - 0.5),
            item[0]["a_id"],
            item[0]["b_id"],
        ),
    )
    for row, score in uncertain_order:
        uncertain_count = sum(
            value["sampling"] == "uncertain"
            for value in selected.values()
        )
        if uncertain_count >= uncertainty_count:
            break
        pair_id = make_pair_id(row["a_id"], row["b_id"])
        if pair_id in selected:
            continue
        story = story_key(row)
        if per_story[story] >= max_per_story:
            continue
        selected[pair_id] = {
            "pair_id": pair_id,
            "a_id": row["a_id"],
            "b_id": row["b_id"],
            "score": float(score),
            "sampling": "uncertain",
        }
        per_story[story] += 1

    pool = [
        (row, float(score))
        for row, score in indexed
        if make_pair_id(row["a_id"], row["b_id"]) not in selected
    ]
    rng.shuffle(pool)
    for row, score in pool:
        if sum(value["sampling"] == "random" for value in selected.values()) >= random_count:
            break
        story = story_key(row)
        if per_story[story] >= max_per_story:
            continue
        pair_id = make_pair_id(row["a_id"], row["b_id"])
        selected[pair_id] = {
            "pair_id": pair_id,
            "a_id": row["a_id"],
            "b_id": row["b_id"],
            "score": float(score),
            "sampling": "random",
        }
        per_story[story] += 1

    return sorted(
        selected.values(),
        key=lambda row: (row["sampling"] != "uncertain", row["pair_id"]),
    )


select_learning_pairs = select_active_pairs
