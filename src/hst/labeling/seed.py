"""Baseline seeding for story-level annotation."""

from __future__ import annotations

from typing import Any

from hst.blocking import find_candidates
from hst.cluster import cluster_headlines
from hst.embed import encode_titles
from hst.schemas import BlockingCandidate, StoryLabel
from hst.tracking import story_id
from hst.window import parse_headline_time


def seed_stories(
    records: list[dict[str, Any]],
    cache_path: str,
    *,
    k: int = 15,
    window_hours: int = 72,
    tau: float = 0.65,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    english = [record for record in records if record.get("lang") == "en"]
    if not english:
        raise ValueError("the snapshot contains no English headlines to seed")
    ids = [record["id"] for record in english]
    timestamps = []
    for record in english:
        timestamp = parse_headline_time(record)
        if timestamp is None:
            raise ValueError(
                "every seeded headline must have a valid publication or first-seen time"
            )
        timestamps.append(timestamp)
    embeddings = encode_titles([record["title_clean"] for record in english], cache_path)
    if embeddings.shape[0] != len(ids):
        raise ValueError("embedding count does not match the English snapshot")
    candidates = find_candidates(
        embeddings,
        timestamps,
        ids,
        k=k,
        window_hours=window_hours,
    )
    clusters = cluster_headlines(ids, candidates, tau)
    stories = [
        StoryLabel(
            story_id=story_id(cluster),
            headline_ids=sorted(cluster),
        ).model_dump(mode="json")
        for cluster in clusters
    ]
    if len({story["story_id"] for story in stories}) != len(stories):
        raise ValueError("story ID collision while seeding the annotation set")
    return stories, [
        BlockingCandidate.model_validate(candidate).model_dump(mode="json")
        for candidate in candidates
    ]
