"""Convert story-level labels into schema-validated pair labels."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

from hst.config import SEED
from hst.schemas import BlockingCandidate, PairLabel, StoryLabel, make_pair_id


def export_story_pairs(
    stories: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    headline_ids: list[str],
    *,
    seed: int = SEED,
    labeled_at: datetime | None = None,
) -> list[dict[str, Any]]:
    if len(headline_ids) != len(set(headline_ids)):
        raise ValueError("snapshot headline IDs must be unique")
    expected_ids = set(headline_ids)
    membership: dict[str, str] = {}
    excluded_stories: set[str] = set()
    seen_story_ids: set[str] = set()
    for raw_story in stories:
        story = StoryLabel.model_validate(raw_story)
        if story.story_id in seen_story_ids:
            raise ValueError(f"duplicate story label: {story.story_id}")
        seen_story_ids.add(story.story_id)
        if story.ambiguous or story.roundup:
            excluded_stories.add(story.story_id)
        for headline_id in story.headline_ids:
            if headline_id not in expected_ids:
                raise ValueError(f"story label references unknown headline {headline_id}")
            if headline_id in membership:
                raise ValueError(f"headline {headline_id} appears in multiple story labels")
            membership[headline_id] = story.story_id
    missing = expected_ids - membership.keys()
    if missing:
        raise ValueError(f"{len(missing)} snapshot headlines have no story label")

    eligible = {
        headline_id: story_id
        for headline_id, story_id in membership.items()
        if story_id not in excluded_stories
    }
    candidate_map: dict[tuple[str, str], float] = {}
    for raw_candidate in candidates:
        candidate = BlockingCandidate.model_validate(raw_candidate)
        a_id, b_id = candidate.a_id, candidate.b_id
        if a_id not in expected_ids or b_id not in expected_ids:
            raise ValueError("blocking candidate references a headline outside the snapshot")
        score = candidate.cosine
        if (a_id, b_id) in candidate_map:
            raise ValueError("blocking candidates contain a duplicate pair")
        candidate_map[(a_id, b_id)] = score

    timestamp = labeled_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("labeled_at must include a timezone")
    timestamp = timestamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    labels: dict[tuple[str, str], int] = {}
    for pair in candidate_map:
        if pair[0] in eligible and pair[1] in eligible:
            labels[pair] = int(eligible[pair[0]] == eligible[pair[1]])

    positive_count = sum(labels.values())
    random_target = max(50, positive_count)
    candidate_set = set(candidate_map)
    random_pool = [
        pair
        for pair in combinations(sorted(eligible), 2)
        if eligible[pair[0]] != eligible[pair[1]] and pair not in candidate_set
    ]
    rng = random.Random(seed)
    rng.shuffle(random_pool)
    for pair in random_pool[:random_target]:
        labels[pair] = 0

    rows = [
        PairLabel(
            pair_id=make_pair_id(*pair),
            a_id=pair[0],
            b_id=pair[1],
            label=label,
            ambiguous=False,
            label_source="human_story",
            round=1,
            labeled_at=timestamp,
        ).model_dump(mode="json")
        for pair, label in sorted(labels.items())
    ]
    return rows
