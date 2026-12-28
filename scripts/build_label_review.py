"""Build a blind list of gold pairs for the owner to recheck, plus a key saying why each was picked.

The list opens in the labeling tool's pair mode. Open the key only after labeling.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from hst.config import SEED
from hst.labeling.io import read_jsonl, write_jsonl
from hst.schemas import AgreementRelabel, BlockingCandidate, PairLabel, StoryLabel

GOLD = Path("eval/gold")


def cross_encoder_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Held-out scores by pair, skipping final-week scores, whose model may have seen the pair."""
    return {
        row["pair_id"]: row["cross_encoder_score"]
        for row in rows
        if row["partition"] != "temporal_test"
    }


def select_review(
    pairs: list[dict[str, Any]],
    story_of: dict[str, str],
    cosine: dict[str, float],
    cross_encoder: dict[str, float],
    *,
    n_different: int,
    n_same: int,
    n_random: int,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Pick suspicious pairs for each model and label, then random pairs for each label.

    Different-story picks use each pair of stories once, and same-story picks use each story at
    most twice, so one large story cannot fill the list.
    """
    pairs = sorted((row for row in pairs if not row["ambiguous"]), key=lambda row: row["pair_id"])
    picked: dict[str, dict[str, Any]] = {}

    def add(row: dict[str, Any], reason: str) -> None:
        pair_id = row["pair_id"]
        entry = picked.setdefault(
            pair_id,
            {
                "pair_id": pair_id,
                "a_id": row["a_id"],
                "b_id": row["b_id"],
                "gold_label": row["label"],
                "cosine": cosine.get(pair_id),
                "cross_encoder": cross_encoder.get(pair_id),
                "reasons": [],
            },
        )
        entry["reasons"].append(reason)

    # Random pairs come first and from every pair, so they stay an unbiased sample of each label.
    rng = random.Random(seed)
    for label, name in ((0, "different"), (1, "same")):
        pool = [row for row in pairs if row["label"] == label]
        for row in rng.sample(pool, min(n_random, len(pool))):
            add(row, f"random_{name}")

    for label, count, cap, name in (
        (0, n_different, 1, "different_but_similar"),
        (1, n_same, 2, "same_but_dissimilar"),
    ):
        for method, scores in (("cosine", cosine), ("cross_encoder", cross_encoder)):
            pool = [row for row in pairs if row["label"] == label and row["pair_id"] in scores]
            pool.sort(key=lambda row: scores[row["pair_id"]], reverse=label == 0)
            used: Counter[frozenset[str]] = Counter()
            taken = 0
            for row in pool:
                stories = frozenset((story_of[row["a_id"]], story_of[row["b_id"]]))
                if taken == count:
                    break
                if used[stories] == cap:
                    continue
                used[stories] += 1
                taken += 1
                add(row, f"{name}:{method}")

    rows = [picked[pair_id] for pair_id in sorted(picked)]
    rng.shuffle(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cross-encoder-scores",
        type=Path,
        default=Path("scratch/cross_encoder_oof_complete/cross_encoder_scores.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=GOLD / "label_review.jsonl")
    parser.add_argument("--key", type=Path, default=GOLD / "label_review_key.jsonl")
    parser.add_argument("--different", type=int, default=30, help="per model")
    parser.add_argument("--same", type=int, default=10, help="per model")
    parser.add_argument("--random", type=int, default=15, help="per label")
    parser.add_argument("--force", action="store_true", help="overwrite an existing list")
    args = parser.parse_args()
    if not args.force and (args.output.exists() or args.key.exists()):
        print("review list already exists and may hold labels; pass --force to replace it")
        return 1

    pairs = read_jsonl(GOLD / "pairs.jsonl", PairLabel)
    pair_ids = {frozenset((row["a_id"], row["b_id"])): row["pair_id"] for row in pairs}
    cosine = {
        pair_ids[key]: row["cosine"]
        for row in read_jsonl(GOLD / "blocking_candidates.jsonl", BlockingCandidate)
        if (key := frozenset((row["a_id"], row["b_id"]))) in pair_ids
    }
    story_of = {
        headline_id: story["story_id"]
        for story in read_jsonl(GOLD / "stories.jsonl", StoryLabel)
        for headline_id in story["headline_ids"]
    }
    rows = select_review(
        pairs,
        story_of,
        cosine,
        cross_encoder_scores(read_jsonl(args.cross_encoder_scores)),
        n_different=args.different,
        n_same=args.same,
        n_random=args.random,
    )
    blank = [
        {key: row[key] for key in ("pair_id", "a_id", "b_id")} | {"label": None, "ambiguous": False}
        for row in rows
    ]
    write_jsonl(args.output, blank, AgreementRelabel)
    write_jsonl(args.key, rows)
    print(f"wrote {len(rows)} blank pairs to {args.output} and the key to {args.key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
