"""Story-grouped and temporal splits without cross-boundary pair leakage."""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from typing import Any

from hst.config import SEED
from hst.window import parse_headline_time


def group_split(
    pairs: list[dict[str, Any]],
    story_by_headline: dict[str, str],
    *,
    test_fraction: float = 0.2,
    seed: int = SEED,
) -> dict[str, Any]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    story_ids = sorted(set(story_by_headline.values()))
    if len(story_ids) < 2:
        raise ValueError("group split requires at least two stories")
    shuffled = story_ids[:]
    random.Random(seed).shuffle(shuffled)
    test_count = min(len(story_ids) - 1, max(1, round(len(story_ids) * test_fraction)))
    test_stories = set(shuffled[:test_count])
    train_stories = set(story_ids) - test_stories
    train, test, excluded = [], [], []
    for pair in pairs:
        try:
            a_story = story_by_headline[pair["a_id"]]
            b_story = story_by_headline[pair["b_id"]]
        except KeyError as error:
            raise ValueError(
                f"pair references headline without a story label: {error.args[0]}"
            ) from error
        a_test, b_test = a_story in test_stories, b_story in test_stories
        if a_test != b_test:
            excluded.append(pair)
        elif a_test:
            test.append(pair)
        else:
            train.append(pair)
    return {
        "train": train,
        "test": test,
        "excluded": excluded,
        "train_story_ids": sorted(train_stories),
        "test_story_ids": sorted(test_stories),
    }


def temporal_split(
    pairs: list[dict[str, Any]],
    headline_times: dict[str, str | datetime],
    cutoff: date | datetime,
) -> dict[str, Any]:
    cutoff_date = cutoff.date() if isinstance(cutoff, datetime) else cutoff
    parsed_times = {}
    for headline_id, value in headline_times.items():
        if isinstance(value, datetime):
            parsed_times[headline_id] = value.date()
        else:
            record_time = parse_headline_time({"published_at": value})
            if record_time is None:
                raise ValueError(f"invalid timestamp for headline {headline_id}")
            parsed_times[headline_id] = record_time.date()
    train, test, excluded = [], [], []
    for pair in pairs:
        try:
            a_date, b_date = parsed_times[pair["a_id"]], parsed_times[pair["b_id"]]
        except KeyError as error:
            raise ValueError(
                f"pair references headline without a timestamp: {error.args[0]}"
            ) from error
        a_test, b_test = a_date > cutoff_date, b_date > cutoff_date
        if a_test != b_test:
            excluded.append(pair)
        elif a_test:
            test.append(pair)
        else:
            train.append(pair)
    return {"train": train, "test": test, "excluded": excluded}


def phase4_splits(
    pairs: list[dict[str, Any]],
    story_by_headline: dict[str, str],
    headline_times: dict[str, str | datetime],
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = SEED,
    cutoff: date | datetime | None = None,
) -> dict[str, Any]:
    """Create fixed story-grouped and latest-ISO-week temporal splits."""
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than one")

    story_ids = sorted(set(story_by_headline.values()))
    if len(story_ids) < 3:
        raise ValueError("Phase 4 group split requires at least three stories")
    shuffled = story_ids[:]
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(story_ids) * test_fraction))
    validation_count = max(1, round(len(story_ids) * validation_fraction))
    if test_count + validation_count >= len(story_ids):
        raise ValueError("not enough stories for non-empty train, validation, and test splits")

    test_stories = set(shuffled[:test_count])
    validation_stories = set(shuffled[test_count:test_count + validation_count])
    train_stories = set(story_ids) - test_stories - validation_stories
    assignments = {
        story_id: (
            "test" if story_id in test_stories
            else "validation" if story_id in validation_stories
            else "train"
        )
        for story_id in story_ids
    }

    grouped_pairs: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
        "excluded": [],
    }
    for pair in pairs:
        try:
            a_split = assignments[story_by_headline[pair["a_id"]]]
            b_split = assignments[story_by_headline[pair["b_id"]]]
        except KeyError as error:
            raise ValueError(
                f"pair references headline without a story label: {error.args[0]}"
            ) from error
        if a_split == b_split:
            grouped_pairs[a_split].append(pair)
        else:
            grouped_pairs["excluded"].append(pair)

    parsed_times: dict[str, date] = {}
    for headline_id, value in headline_times.items():
        if isinstance(value, datetime):
            parsed_times[headline_id] = value.date()
        else:
            parsed = parse_headline_time({"published_at": value})
            if parsed is None:
                raise ValueError(f"invalid timestamp for headline {headline_id}")
            parsed_times[headline_id] = parsed.date()
    story_dates: dict[str, list[date]] = {story_id: [] for story_id in story_ids}
    for headline_id, story_id in story_by_headline.items():
        try:
            story_dates[story_id].append(parsed_times[headline_id])
        except KeyError as error:
            raise ValueError(f"headline has no timestamp: {headline_id}") from error
    if any(not dates for dates in story_dates.values()):
        raise ValueError("every labeled story must contain a timestamped headline")

    latest_date = max(parsed_times.values())
    if cutoff is None:
        latest_week_start = latest_date - timedelta(days=latest_date.weekday())
        cutoff_date = latest_week_start - timedelta(days=1)
    else:
        cutoff_date = cutoff.date() if isinstance(cutoff, datetime) else cutoff
    temporal_assignment = {}
    for story_id, dates in story_dates.items():
        if all(value <= cutoff_date for value in dates):
            temporal_assignment[story_id] = "train"
        elif all(value > cutoff_date for value in dates):
            temporal_assignment[story_id] = "test"
        else:
            temporal_assignment[story_id] = "excluded"
    if "train" not in temporal_assignment.values() or "test" not in temporal_assignment.values():
        raise ValueError("temporal cutoff must leave at least one train story and one test story")

    temporal_pairs: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "test": [],
        "excluded": [],
    }
    for pair in pairs:
        try:
            a_split = temporal_assignment[story_by_headline[pair["a_id"]]]
            b_split = temporal_assignment[story_by_headline[pair["b_id"]]]
        except KeyError as error:
            raise ValueError(
                f"pair references headline without a story label: {error.args[0]}"
            ) from error
        if a_split == b_split and a_split != "excluded":
            temporal_pairs[a_split].append(pair)
        else:
            temporal_pairs["excluded"].append(pair)

    return {
        "seed": seed,
        "group": {
            "story_assignment": assignments,
            "train": grouped_pairs["train"],
            "validation": grouped_pairs["validation"],
            "test": grouped_pairs["test"],
            "excluded": grouped_pairs["excluded"],
            "train_story_ids": sorted(train_stories),
            "validation_story_ids": sorted(validation_stories),
            "test_story_ids": sorted(test_stories),
        },
        "temporal": {
            "cutoff": cutoff_date.isoformat(),
            "test_period_start": (cutoff_date + timedelta(days=1)).isoformat(),
            "story_assignment": temporal_assignment,
            "train": temporal_pairs["train"],
            "test": temporal_pairs["test"],
            "excluded": temporal_pairs["excluded"],
            "train_story_ids": sorted(
                story_id for story_id, split in temporal_assignment.items() if split == "train"
            ),
            "test_story_ids": sorted(
                story_id for story_id, split in temporal_assignment.items() if split == "test"
            ),
            "excluded_story_ids": sorted(
                story_id for story_id, split in temporal_assignment.items()
                if split == "excluded"
            ),
        },
    }
