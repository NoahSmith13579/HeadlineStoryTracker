"""Apply the owner's approved changes in eval/gold/story_changes.csv to the gold stories.

Afterwards rebuild the pairs, splits, models, and metrics (see README, "Reproducing it").
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from hst.labeling.io import read_jsonl, write_jsonl
from hst.schemas import StoryLabel
from hst.tracking import story_id

GOLD = Path("eval/gold")


def apply_changes(
    stories: list[dict[str, Any]], changes: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Apply splits, then merges, then roundup flags. Edited stories lose the reviewed flag."""
    decisions = {row["change"]: row["decision"].strip().lower() for row in changes}
    undecided = [change for change, value in decisions.items() if value not in ("yes", "no")]
    if undecided:
        raise ValueError(f"changes without a yes or no decision: {undecided}")
    approved = [row for row in changes if decisions[row["change"]] == "yes"]
    result = {
        row["story_id"]: {**row, "headline_ids": list(row["headline_ids"])} for row in stories
    }

    for row in approved:
        if row["action"].startswith("split"):
            source = result[row["story_ids"]]
            for headline_id in row["headline_ids"].split():
                source["headline_ids"].remove(headline_id)
                source["reviewed"] = False
                # The plain one-headline ID may already belong to the story being split.
                new_id = story_id([headline_id, "split"])
                if new_id in result:
                    raise ValueError(f"story ID already exists: {new_id}")
                result[new_id] = {
                    "story_id": new_id,
                    "headline_ids": [headline_id],
                    "ambiguous": False,
                    "roundup": "roundup" in row["action"],
                    "reviewed": False,
                }

    current = {name: name for name in result}  # original story -> story it now belongs to
    for row in approved:
        if row["action"] == "merge stories":
            members = sorted({current[name] for name in row["story_ids"].split()})
            keep = max(members, key=lambda name: (len(result[name]["headline_ids"]), name))
            for name in members:
                if name != keep:
                    result[keep]["headline_ids"] += result.pop(name)["headline_ids"]
            result[keep]["reviewed"] = False
            current = {old: keep if new in members else new for old, new in current.items()}
        elif row["action"] == "mark as roundup":
            result[current[row["story_ids"]]].update(roundup=True, reviewed=False)

    before = sorted(name for row in stories for name in row["headline_ids"])
    after = sorted(name for row in result.values() for name in row["headline_ids"])
    if before != after or not all(row["headline_ids"] for row in result.values()):
        raise ValueError("changes must keep every headline in exactly one non-empty story")
    for row in result.values():
        row["headline_ids"].sort()
    return sorted(result.values(), key=lambda row: row["story_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=Path, default=GOLD / "stories.jsonl")
    parser.add_argument("--changes", type=Path, default=GOLD / "story_changes.csv")
    parser.add_argument("--metrics", type=Path, default=GOLD / "metrics.json")
    args = parser.parse_args()
    stories = read_jsonl(args.stories, StoryLabel)
    with args.changes.open(encoding="utf-8-sig", newline="") as handle:
        changed = apply_changes(stories, list(csv.DictReader(handle)))
    write_jsonl(args.stories, changed, StoryLabel)
    # The cross-encoder was trained on the old labels, so its results no longer apply.
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    if metrics.pop("cross_encoder_level", None) is not None:
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"stories: {len(stories)} -> {len(changed)}; rebuild pairs, splits, and metrics next")
    return 0


if __name__ == "__main__":
    sys.exit(main())
