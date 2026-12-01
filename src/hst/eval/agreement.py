"""Pair sampling and inter-annotator agreement calculations."""

from __future__ import annotations

import csv
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hst.config import SEED
from hst.schemas import AgreementRelabel, BlockingCandidate, PairLabel


def sample_agreement_pairs(
    pairs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    per_class: int = 50,
    seed: int = SEED,
    exclude_pair_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    excluded = exclude_pair_ids or set()
    candidate_scores = {}
    for raw_candidate in candidates:
        candidate = BlockingCandidate.model_validate(raw_candidate)
        key = (candidate.a_id, candidate.b_id)
        if key in candidate_scores:
            raise ValueError(f"duplicate blocking candidate pair: {key}")
        candidate_scores[key] = candidate.cosine
    positive = []
    hard_negative = []
    seen = set()
    for raw_pair in pairs:
        pair = PairLabel.model_validate(raw_pair)
        if pair.pair_id in seen:
            raise ValueError(f"duplicate pair label: {pair.pair_id}")
        seen.add(pair.pair_id)
        if pair.label_source != "human_story" or pair.ambiguous:
            continue
        if pair.pair_id in excluded:
            continue
        key = (pair.a_id, pair.b_id)
        if pair.ambiguous:
            continue
        if pair.label == 1:
            positive.append(pair)
        elif key in candidate_scores:
            hard_negative.append(pair)
    if len(positive) < per_class:
        raise ValueError(
            f"agreement sampling needs {per_class} positive pairs; found {len(positive)}"
        )
    if len(hard_negative) < per_class:
        raise ValueError(
            f"agreement sampling needs {per_class} hard negatives; found {len(hard_negative)}"
        )

    hard_negative.sort(
        key=lambda pair: candidate_scores[(pair.a_id, pair.b_id)],
        reverse=True,
    )
    hard_pool = hard_negative[: max(per_class, 2 * per_class)]
    rng = random.Random(seed)
    selected = rng.sample(positive, per_class) + rng.sample(hard_pool, per_class)
    rng.shuffle(selected)
    return [
        AgreementRelabel(
            pair_id=pair.pair_id,
            a_id=pair.a_id,
            b_id=pair.b_id,
        ).model_dump(mode="json")
        for pair in selected
    ]


def cohens_kappa(first: Sequence[int], second: Sequence[int]) -> float | None:
    if len(first) != len(second) or not first:
        raise ValueError("Cohen's kappa needs equally sized, non-empty annotations")
    if any(value not in (0, 1) for value in (*first, *second)):
        raise ValueError("Cohen's kappa annotations must be binary")
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / len(first)
    first_positive = sum(first) / len(first)
    second_positive = sum(second) / len(second)
    expected = first_positive * second_positive + (1 - first_positive) * (1 - second_positive)
    if expected == 1.0:
        return None
    return (observed - expected) / (1 - expected)


def agreement_metrics(
    gold_pairs: list[dict[str, Any]],
    relabels: list[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    gold_by_id = {}
    for raw_pair in gold_pairs:
        pair = PairLabel.model_validate(raw_pair)
        if pair.pair_id in gold_by_id:
            raise ValueError(f"duplicate gold pair: {pair.pair_id}")
        gold_by_id[pair.pair_id] = pair

    first, second = [], []
    seen = set()
    ambiguous_count = 0
    for raw_relabel in relabels:
        relabel = AgreementRelabel.model_validate(raw_relabel)
        if relabel.pair_id in seen:
            raise ValueError(f"duplicate agreement relabel: {relabel.pair_id}")
        seen.add(relabel.pair_id)
        if relabel.pair_id not in gold_by_id:
            raise ValueError(f"agreement pair {relabel.pair_id} is absent from gold pairs")
        gold = gold_by_id[relabel.pair_id]
        if (relabel.a_id, relabel.b_id) != (gold.a_id, gold.b_id):
            raise ValueError(f"headline IDs do not match for pair {relabel.pair_id}")
        if relabel.ambiguous or gold.ambiguous:
            ambiguous_count += 1
            continue
        if relabel.label is None:
            raise ValueError(f"agreement pair {relabel.pair_id} has not been relabeled")
        first.append(gold.label)
        second.append(relabel.label)
    if not first:
        raise ValueError("agreement report requires at least one non-ambiguous relabel")

    raw_agreement = sum(a == b for a, b in zip(first, second, strict=True)) / len(first)
    kappa = cohens_kappa(first, second)
    rng = random.Random(seed)
    raw_samples = []
    kappa_samples = []
    for _ in range(n_bootstrap):
        indexes = [rng.randrange(len(first)) for _ in first]
        sample_first = [first[index] for index in indexes]
        sample_second = [second[index] for index in indexes]
        raw_samples.append(
            sum(a == b for a, b in zip(sample_first, sample_second, strict=True))
            / len(sample_first)
        )
        sample_kappa = cohens_kappa(sample_first, sample_second)
        if sample_kappa is not None:
            kappa_samples.append(sample_kappa)
    return {
        "raw_agreement": raw_agreement,
        "raw_agreement_ci": _percentile_interval(raw_samples),
        "cohens_kappa": kappa,
        "cohens_kappa_ci": _percentile_interval(kappa_samples),
        "n": len(first),
        "n_ambiguous": ambiguous_count,
        "n_bootstrap_valid_kappa": len(kappa_samples),
        "model_version": "human_story",
    }


def write_disagreements(
    path: str | Path,
    gold_pairs: list[dict[str, Any]],
    relabels: list[dict[str, Any]],
) -> None:
    gold_by_id = {}
    for raw_pair in gold_pairs:
        pair = PairLabel.model_validate(raw_pair)
        if pair.pair_id in gold_by_id:
            raise ValueError(f"duplicate gold pair: {pair.pair_id}")
        gold_by_id[pair.pair_id] = pair
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("pair_id", "a_id", "b_id", "gold_label", "relabel"),
        )
        writer.writeheader()
        for raw_relabel in relabels:
            relabel = AgreementRelabel.model_validate(raw_relabel)
            if relabel.pair_id not in gold_by_id:
                raise ValueError(f"agreement pair {relabel.pair_id} is absent from gold pairs")
            gold = gold_by_id[relabel.pair_id]
            if (relabel.a_id, relabel.b_id) != (gold.a_id, gold.b_id):
                raise ValueError(f"headline IDs do not match for pair {relabel.pair_id}")
            if relabel.ambiguous or gold.ambiguous or relabel.label is None:
                continue
            if gold.label != relabel.label:
                writer.writerow({
                    "pair_id": relabel.pair_id,
                    "a_id": relabel.a_id,
                    "b_id": relabel.b_id,
                    "gold_label": gold.label,
                    "relabel": relabel.label,
                })


def _percentile_interval(values: list[float]) -> list[float]:
    if not values:
        return []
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
