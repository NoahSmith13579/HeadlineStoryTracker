"""Balanced, reproducible headline selection for the Phase 3 gold snapshot."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import date
from typing import Any

from hst.config import SEED
from hst.window import parse_headline_time


def select_snapshot(
    records: list[dict[str, Any]],
    start: date,
    end: date,
    *,
    limit: int = 1000,
    minimum: int = 800,
    minimum_weeks: int = 2,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    if start > end:
        raise ValueError("start date must be on or before end date")
    if not 1 <= minimum <= limit <= 1000:
        raise ValueError("snapshot sizes must satisfy 1 <= minimum <= limit <= 1000")
    if minimum_weeks < 1:
        raise ValueError("minimum_weeks must be at least one")

    eligible_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("lang") != "en":
            continue
        timestamp = parse_headline_time(record)
        if timestamp is None or not start <= timestamp.date() <= end:
            continue
        eligible_by_id.setdefault(record["id"], record)

    eligible = list(eligible_by_id.values())
    weeks = {
        (timestamp.isocalendar().year, timestamp.isocalendar().week)
        for record in eligible
        if (timestamp := parse_headline_time(record)) is not None
    }
    if len(weeks) < minimum_weeks:
        raise ValueError(
            f"snapshot needs headlines from at least {minimum_weeks} ISO weeks; found {len(weeks)}"
        )

    buckets: dict[date, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in eligible:
        timestamp = parse_headline_time(record)
        if timestamp is not None:
            buckets[timestamp.date()][record["source_id"]].append(record)

    rng = random.Random(seed)
    days = sorted(buckets)
    source_order = {}
    source_positions = {}
    for day in days:
        sources = sorted(buckets[day])
        for source in sources:
            rng.shuffle(buckets[day][source])
        rng.shuffle(sources)
        source_order[day] = sources
        source_positions[day] = 0

    selected = []
    while len(selected) < limit:
        advanced = False
        for day in days:
            sources = source_order[day]
            for offset in range(len(sources)):
                index = (source_positions[day] + offset) % len(sources)
                source = sources[index]
                if buckets[day][source]:
                    selected.append(buckets[day][source].pop())
                    source_positions[day] = (index + 1) % len(sources)
                    advanced = True
                    break
            if len(selected) >= limit:
                break
        if not advanced:
            break
    if len(selected) < minimum:
        raise ValueError(
            f"snapshot needs at least {minimum} English headlines in the selected date range; "
            f"found {len(selected)}"
        )
    return sorted(selected, key=lambda record: (record["id"], record["source_id"]))
