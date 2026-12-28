"""Load archived weekly active-label bundles and split them for candidate training."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from hst.labeling.io import read_jsonl
from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

WEEKLY_STORY_PREFIX = "weekly:"


@dataclass
class WeeklyBundles:
    """Every archived weekly label with its week, snapshot headlines, and tracked stories."""

    pairs: list[dict[str, Any]] = field(default_factory=list)
    headlines: dict[str, dict[str, Any]] = field(default_factory=dict)
    story_by_headline: dict[str, str] = field(default_factory=dict)
    week_by_pair: dict[str, str] = field(default_factory=dict)
    story_pairs_by_id: dict[str, tuple[str, str]] = field(default_factory=dict)
    manifest_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def weeks(self) -> list[str]:
        return sorted(set(self.week_by_pair.values()))


def load_weekly_bundles(manifest: str | Path) -> WeeklyBundles:
    """Read ``eval/weekly/manifest.jsonl`` and every bundle it lists, validating consistency."""
    manifest_path = Path(manifest)
    bundles = WeeklyBundles(manifest_rows=read_jsonl(manifest_path))
    bundle_ids: set[str] = set()

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else manifest_path.parent / path

    for bundle in bundles.manifest_rows:
        bundle_id = str(bundle["bundle_id"])
        if bundle_id in bundle_ids:
            raise ValueError(f"duplicate weekly bundle ID in manifest: {bundle_id}")
        bundle_ids.add(bundle_id)
        week = str(bundle["week"])
        match = re.fullmatch(r"(\d{4})-W(\d{2})", week)
        if match is None:
            raise ValueError(f"invalid ISO week in temporal manifest: {week}")
        date.fromisocalendar(int(match.group(1)), int(match.group(2)), 1)

        weekly_pairs = read_jsonl(resolve(bundle["pairs"]), PairLabel)
        weekly_headlines = read_jsonl(resolve(bundle["snapshot"]), HeadlineRecord)
        snapshot_ids = {row["id"] for row in weekly_headlines}
        weekly_stories = read_jsonl(resolve(bundle["stories"]), StoryLabel)
        for headline in weekly_headlines:
            headline_id = headline["id"]
            previous = bundles.headlines.get(headline_id)
            if previous is not None and previous != headline:
                raise ValueError(f"weekly snapshots disagree about headline {headline_id}")
            bundles.headlines[headline_id] = headline
        story_by_headline: dict[str, str] = {}
        for story in weekly_stories:
            for headline_id in story["headline_ids"]:
                if headline_id in story_by_headline:
                    raise ValueError(
                        f"headline {headline_id} appears in multiple stories for {week}"
                    )
                story_by_headline[headline_id] = story["story_id"]
        for headline_id, story_id in story_by_headline.items():
            # The first bundle that saw a headline fixes its tracked story.
            bundles.story_by_headline.setdefault(headline_id, story_id)
        for pair in weekly_pairs:
            pair_id = pair["pair_id"]
            if pair_id in bundles.week_by_pair:
                raise ValueError(f"duplicate labeled pair across weekly bundles: {pair_id}")
            missing_headlines = {pair["a_id"], pair["b_id"]} - snapshot_ids
            if missing_headlines:
                raise ValueError(
                    "weekly labels reference headlines absent from their snapshot: "
                    f"{sorted(missing_headlines)}"
                )
            try:
                bundles.story_pairs_by_id[pair_id] = (
                    story_by_headline[pair["a_id"]],
                    story_by_headline[pair["b_id"]],
                )
            except KeyError as error:
                raise ValueError(
                    f"weekly label endpoint lacks a story assignment: {error.args[0]}"
                ) from error
            bundles.week_by_pair[pair_id] = week
            bundles.pairs.append(pair)
    return bundles


def _usable(pair: dict[str, Any]) -> bool:
    return (
        not pair.get("ambiguous", False)
        and pair.get("label") in (0, 1)
        and pair.get("label_source") != "weak"
    )


def split_weekly_for_candidate(
    bundles: WeeklyBundles,
    *,
    excluded_headline_ids: set[str],
) -> dict[str, Any]:
    """Split weekly labels into candidate training pairs and the latest week's random audit.

    Every usable label from weeks before the latest trains the candidate. The latest week is
    held out entirely: its random audit is the unbiased evaluation set, and its uncertainty
    labels wait until the following week so they never train the model they evaluate. Pairs
    touching ``excluded_headline_ids`` (gold validation and test headlines) are dropped.
    """
    weeks = bundles.weeks
    latest_week = weeks[-1] if weeks else None
    training: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    dropped_for_gold_overlap = 0
    for pair in bundles.pairs:
        if not _usable(pair):
            continue
        if {pair["a_id"], pair["b_id"]} & excluded_headline_ids:
            dropped_for_gold_overlap += 1
            continue
        week = bundles.week_by_pair[pair["pair_id"]]
        if week == latest_week:
            if pair.get("sampling") == "random":
                audit.append(pair)
        else:
            training.append(pair)
    return {
        "latest_week": latest_week,
        "training_weeks": [week for week in weeks if week != latest_week],
        "training_pairs": training,
        "audit_pairs": audit,
        "dropped_for_gold_overlap": dropped_for_gold_overlap,
    }


def weekly_story_map(bundles: WeeklyBundles) -> dict[str, str]:
    """Tracked weekly story IDs, namespaced so they never collide with gold story IDs."""
    return {
        headline_id: f"{WEEKLY_STORY_PREFIX}{story_id}"
        for headline_id, story_id in bundles.story_by_headline.items()
    }
