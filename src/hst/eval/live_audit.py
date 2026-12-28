"""Running precision and recall of live same-story decisions on random weekly audits."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from hst.config import SEED
from hst.eval.metrics import _percentile_interval
from hst.eval.weekly import WeeklyBundles, _usable
from hst.models.calibrate import reliability_diagram


def wilson_interval(successes: int, n: int) -> list[float] | None:
    """Wilson 95% interval, which stays informative when every trial succeeds."""
    if n == 0:
        return None
    z = 1.959963984540054
    value = successes / n
    denominator = 1 + z**2 / n
    center = (value + z**2 / (2 * n)) / denominator
    margin = z * ((value * (1 - value) / n + z**2 / (4 * n**2)) ** 0.5) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def audit_metrics(
    labels: Sequence[int],
    predictions: Sequence[bool],
    story_pairs: Sequence[tuple[str, str]],
    *,
    n_bootstrap: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Precision and recall with Wilson intervals plus a story bootstrap.

    A metric whose denominator is zero is ``None``, and bootstrap replicates where it is
    undefined are left out rather than counted as zero.
    """
    if not len(labels) == len(predictions) == len(story_pairs):
        raise ValueError("labels, predictions, and story pairs must have the same length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    def counts(weights: Sequence[int]) -> tuple[int, int, int]:
        hits = predicted = positive = 0
        for label, guess, weight in zip(labels, predictions, weights, strict=True):
            hits += weight * (label == 1 and guess)
            predicted += weight * bool(guess)
            positive += weight * (label == 1)
        return hits, predicted, positive

    hits, predicted, positive = counts([1] * len(labels))
    stories = sorted({story for pair in story_pairs for story in pair})
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {"precision": [], "recall": []}
    for _ in range(n_bootstrap if stories else 0):
        drawn = Counter(rng.choices(stories, k=len(stories)))
        weights = [
            drawn[first] if first == second else drawn[first] * drawn[second]
            for first, second in story_pairs
        ]
        sample_hits, sample_predicted, sample_positive = counts(weights)
        if sample_predicted:
            samples["precision"].append(sample_hits / sample_predicted)
        if sample_positive:
            samples["recall"].append(sample_hits / sample_positive)

    def estimate(name: str, denominator: int) -> dict[str, Any]:
        return {
            "value": hits / denominator if denominator else None,
            "ci_95": wilson_interval(hits, denominator),
            "story_bootstrap_ci_95": _percentile_interval(samples[name]) or None,
            "n": denominator,
        }

    return {
        "precision": estimate("precision", predicted),
        "recall": estimate("recall", positive),
        "n": len(labels),
        "n_positive": positive,
        "n_predicted_positive": predicted,
        "n_true_positive": hits,
    }


def live_audit_report(
    bundles: WeeklyBundles,
    *,
    model_version: str,
    calibration_probabilities: Mapping[str, float] | None = None,
    calibration_model_version: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Score the live story assignments on random pairs, per week and cumulatively.

    A pair is predicted same-story when the bundle's tracked stories put both headlines
    together. Uncertainty-sampled pairs only enter the ``uncertainty_calibration`` check.
    """
    usable = [pair for pair in bundles.pairs if _usable(pair)]
    audit = [pair for pair in usable if pair.get("sampling") == "random"]

    def score(pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        story_pairs = [bundles.story_pairs_by_id[pair["pair_id"]] for pair in pairs]
        return audit_metrics(
            [int(pair["label"]) for pair in pairs],
            [first == second for first, second in story_pairs],
            story_pairs,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ) | {"model_version": model_version}

    weeks = []
    for week in sorted({bundles.week_by_pair[pair["pair_id"]] for pair in audit}):
        weekly = [pair for pair in audit if bundles.week_by_pair[pair["pair_id"]] == week]
        running = [pair for pair in audit if bundles.week_by_pair[pair["pair_id"]] <= week]
        weeks.append({"week": week, **score(weekly), "running": score(running)})

    calibration = None
    if calibration_probabilities is not None:
        uncertain = [
            pair for pair in usable
            if pair.get("sampling") == "uncertain"
            and pair["pair_id"] in calibration_probabilities
        ]
        if uncertain:
            labels = [int(pair["label"]) for pair in uncertain]
            scores = [calibration_probabilities[pair["pair_id"]] for pair in uncertain]
            calibration = reliability_diagram(labels, scores) | {
                "mean_predicted": sum(scores) / len(scores),
                "observed_frequency": sum(labels) / len(labels),
                "observed_frequency_ci_95": wilson_interval(sum(labels), len(labels)),
                "n": len(uncertain),
                "model_version": calibration_model_version,
                "note": "Uncertainty-sampled pairs: a calibration check, not accuracy.",
            }
    return {
        "status": "computed" if audit else "no_random_audit_labels",
        "model_version": model_version,
        "evaluation_sampling": "random",
        "population": "blocking candidate pairs not labeled in an earlier week",
        "interval_method": "Wilson score",
        "n": len(audit),
        "overall": score(audit) if audit else None,
        "weeks": weeks,
        "uncertainty_calibration": calibration,
    }
