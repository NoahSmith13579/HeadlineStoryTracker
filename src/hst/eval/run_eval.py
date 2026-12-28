"""Shared metric-file updates and blocking-recall reporting."""

from __future__ import annotations

import csv
import json
import random
from itertools import combinations
from pathlib import Path
from typing import Any

from hst.config import SEED
from hst.schemas import BlockingCandidate, MetricsFile, StoryLabel, make_pair_id

METRIC_KEYS = (
    "agreement",
    "blocking_recall",
    "pair_level",
    "cluster_level",
    "cross_encoder_level",
    "calibration",
    "ablations",
    "learning_curve",
    "drift",
    "weak_label_audit",
    "weak_label_ablation",
    "live_audit",
    "error_taxonomy",
)


def blocking_recall_metrics(
    stories: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    candidate_ids = {
        make_pair_id(candidate.a_id, candidate.b_id)
        for candidate in (
            BlockingCandidate.model_validate(raw_candidate)
            for raw_candidate in candidates
        )
    }
    per_story: list[tuple[int, int]] = []
    for raw_story in stories:
        story = StoryLabel.model_validate(raw_story)
        if story.ambiguous or story.roundup:
            continue
        pairs = list(combinations(sorted(story.headline_ids), 2))
        if pairs:
            hits = sum(make_pair_id(a_id, b_id) in candidate_ids for a_id, b_id in pairs)
            per_story.append((hits, len(pairs)))
    total_hits = sum(hits for hits, _ in per_story)
    total_pairs = sum(total for _, total in per_story)
    if not total_pairs:
        raise ValueError("blocking recall requires at least one non-ambiguous gold story pair")

    rng = random.Random(seed)
    recalls = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(per_story) for _ in per_story]
        sample_total = sum(total for _, total in sample)
        if sample_total:
            recalls.append(sum(hits for hits, _ in sample) / sample_total)
    return {
        "value": total_hits / total_pairs,
        "ci_95": _percentile_interval(recalls),
        "n": total_pairs,
        "n_stories": len(per_story),
        "model_version": "cosine-blocking-v1",
    }


def weak_label_audit_metrics(
    audited_pairs: list[dict[str, Any]],
    *,
    rule_breakdown: dict[str, dict[str, int]],
    model_version: str,
) -> dict[str, Any]:
    """Summarize manually audited weak positives with a Wilson 95% interval."""
    labeled = [
        row
        for row in audited_pairs
        if not row.get("ambiguous") and row.get("label") in (0, 1)
    ]
    n = len(labeled)
    if not n:
        raise ValueError("weak-label audit requires at least one usable binary label")
    positives = sum(int(row["label"]) for row in labeled)
    value = positives / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (value + z**2 / (2 * n)) / denominator
    margin = z * ((value * (1 - value) / n + z**2 / (4 * n**2)) ** 0.5) / denominator
    return {
        "value": value,
        "ci_95": [max(0.0, center - margin), min(1.0, center + margin)],
        "n": n,
        "n_audited": len(audited_pairs),
        "n_ambiguous_or_unlabeled": len(audited_pairs) - n,
        "n_positive": positives,
        "rule_breakdown": rule_breakdown,
        "interval_method": "Wilson score",
        "model_version": model_version,
    }


def export_pair_errors(
    pairs: list[dict[str, Any]],
    headlines: dict[str, dict[str, Any]],
    scores: list[float],
    path: str | Path,
    *,
    count: int = 50,
    threshold: float = 0.5,
) -> dict[str, int]:
    """Write confident false positives and false negatives with an owner cause field."""
    if len(pairs) != len(scores):
        raise ValueError("pairs and scores must have the same length")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    false_positives = []
    false_negatives = []
    for pair, score in zip(pairs, scores, strict=True):
        row = {
            "a_id": pair["a_id"],
            "b_id": pair["b_id"],
            "a_title": headlines[pair["a_id"]]["title_clean"],
            "b_title": headlines[pair["b_id"]]["title_clean"],
            "score": float(score),
            "a_source": headlines[pair["a_id"]].get("source_id", ""),
            "b_source": headlines[pair["b_id"]].get("source_id", ""),
            "time_gap_hours": pair.get("time_gap_hours", ""),
            "decision_threshold": threshold,
            "cause": "",
        }
        if int(pair["label"]) == 0 and score >= threshold:
            false_positives.append(row)
        if int(pair["label"]) == 1 and score < threshold:
            false_negatives.append(row)
    false_positives.sort(key=lambda row: row["score"], reverse=True)
    false_negatives.sort(key=lambda row: row["score"])
    rows = (
        [{"error_type": "false_positive", **row} for row in false_positives[:count]]
        + [{"error_type": "false_negative", **row} for row in false_negatives[:count]]
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous_causes = {}
    if destination.exists():
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            previous_causes = {
                (row["error_type"], row["a_id"], row["b_id"]): row["cause"]
                for row in csv.DictReader(stream)
                if row.get("cause", "").strip()
            }
    for row in rows:
        key = (row["error_type"], row["a_id"], row["b_id"])
        row["cause"] = previous_causes.get(key, "")
    fieldnames = [
        "error_type", "a_id", "b_id", "a_title", "b_title", "score",
        "a_source", "b_source", "time_gap_hours", "decision_threshold", "cause",
    ]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {"false_positives": len(false_positives[:count]),
            "false_negatives": len(false_negatives[:count])}


def error_taxonomy(path: str | Path, *, model_version: str) -> dict[str, Any]:
    """Count reviewed pair errors by owner-assigned cause; blank causes are unreviewed."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts: dict[str, dict[str, int]] = {}
    unreviewed = 0
    for row in rows:
        cause = (row.get("cause") or "").strip()
        if not cause:
            unreviewed += 1
            continue
        entry = counts.setdefault(cause, {"false_positive": 0, "false_negative": 0})
        entry[row["error_type"]] += 1
    causes = [
        {"cause": cause, **entry, "n": sum(entry.values())} for cause, entry in counts.items()
    ]
    return {
        "model_version": model_version,
        "n": len(rows),
        "n_unreviewed": unreviewed,
        "causes": sorted(causes, key=lambda row: (-row["n"], row["cause"])),
    }


def update_metrics_file(path: str | Path, block: str, result: dict[str, Any]) -> None:
    if block not in METRIC_KEYS:
        raise ValueError(f"unknown metrics block: {block}")
    destination = Path(path)
    if destination.exists():
        metrics = json.loads(destination.read_text(encoding="utf-8"))
    else:
        metrics = {key: None for key in METRIC_KEYS}
    if not isinstance(metrics, dict):
        raise ValueError("metrics file must contain a JSON object")
    metrics.setdefault("agreement", None)
    for key in METRIC_KEYS:
        metrics.setdefault(key, None)
    metrics[block] = result
    validated = MetricsFile.model_validate(metrics)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        validated.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def _percentile_interval(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("bootstrap produced no valid samples")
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
