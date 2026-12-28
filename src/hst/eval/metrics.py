"""Pair and cluster metrics with deterministic story-level bootstrap intervals."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence
from typing import Any


def _validate_binary_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> tuple[list[int], list[float]]:
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if any(value not in (0, 1) for value in y_true):
        raise ValueError("y_true values must be binary")
    labels = [int(value) for value in y_true]
    scores = [float(value) for value in y_score]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores):
        raise ValueError("y_score values must be finite probabilities between 0 and 1")
    return labels, scores


def pair_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    labels, scores = _validate_binary_scores(y_true, y_score)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a probability between 0 and 1")
    positives = sum(labels)
    predicted = [score >= threshold for score in scores]
    true_positive = sum(
        label == 1 and guess
        for label, guess in zip(labels, predicted, strict=True)
    )
    false_positive = sum(
        label == 0 and guess
        for label, guess in zip(labels, predicted, strict=True)
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = true_positive / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    ordered = sorted(zip(scores, labels, strict=True), reverse=True)
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    average_precision = 0.0
    pr_curve = []
    index = 0
    while index < len(ordered):
        score = ordered[index][0]
        while index < len(ordered) and ordered[index][0] == score:
            if ordered[index][1] == 1:
                true_positive += 1
            else:
                false_positive += 1
            index += 1
        curve_precision = true_positive / (true_positive + false_positive)
        curve_recall = true_positive / positives if positives else 0.0
        average_precision += (curve_recall - previous_recall) * curve_precision
        previous_recall = curve_recall
        pr_curve.append({
            "threshold": score,
            "precision": curve_precision,
            "recall": curve_recall,
        })
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": average_precision,
        "pr_curve": pr_curve,
        "n": len(labels),
        "n_positive": positives,
    }


def cluster_metrics(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
) -> dict[str, float | int]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("cluster metrics require at least one item")

    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    contingency: dict[tuple[Hashable, Hashable], int] = Counter(zip(y_true, y_pred, strict=True))
    b3_precision = sum(
        count * count / pred_counts[pred_label]
        for (_, pred_label), count in contingency.items()
    ) / len(y_true)
    b3_recall = sum(
        count * count / true_counts[true_label]
        for (true_label, _), count in contingency.items()
    ) / len(y_true)
    b3_f1 = (
        2 * b3_precision * b3_recall / (b3_precision + b3_recall)
        if b3_precision + b3_recall
        else 0.0
    )

    def choose_two(count: int) -> float:
        return count * (count - 1) / 2

    true_pairs = sum(choose_two(count) for count in true_counts.values())
    pred_pairs = sum(choose_two(count) for count in pred_counts.values())
    shared_pairs = sum(choose_two(count) for count in contingency.values())
    total_pairs = choose_two(len(y_true))
    expected = true_pairs * pred_pairs / total_pairs if total_pairs else 0.0
    maximum = (true_pairs + pred_pairs) / 2
    ari = (
        (shared_pairs - expected) / (maximum - expected)
        if maximum != expected
        else 1.0
    )

    true_entropy = _entropy(true_counts.values(), len(y_true))
    pred_entropy = _entropy(pred_counts.values(), len(y_true))
    conditional_true = _conditional_entropy(contingency, pred_counts, len(y_true), axis=1)
    conditional_pred = _conditional_entropy(contingency, true_counts, len(y_true), axis=0)
    homogeneity = 1.0 - conditional_true / true_entropy if true_entropy else 1.0
    completeness = 1.0 - conditional_pred / pred_entropy if pred_entropy else 1.0
    v_measure = (
        2 * homogeneity * completeness / (homogeneity + completeness)
        if homogeneity + completeness
        else 0.0
    )
    return {
        "b_cubed_precision": b3_precision,
        "b_cubed_recall": b3_recall,
        "b_cubed_f1": b3_f1,
        "ari": ari,
        "v_measure": v_measure,
        "n": len(y_true),
    }


def _entropy(counts: Iterable[int], total: int) -> float:
    return -sum(
        count / total * math.log(count / total)
        for count in counts
        if count
    )


def _conditional_entropy(
    contingency: dict[tuple[Hashable, Hashable], int],
    condition_counts: Counter,
    total: int,
    axis: int,
) -> float:
    by_condition: dict[Hashable, list[int]] = defaultdict(list)
    for (true_label, pred_label), count in contingency.items():
        by_condition[pred_label if axis == 1 else true_label].append(count)
    return sum(
        condition_counts[label] / total
        * _entropy(counts, condition_counts[label])
        for label, counts in by_condition.items()
    )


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
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_by_story(
    y_true: Sequence[int],
    y_score: Sequence[float],
    story_groups: Sequence[str | tuple[str, str]],
    *,
    n_bootstrap: int = 1000,
    threshold: float = 0.5,
    seed: int = 1337,
) -> dict[str, Any]:
    """Bootstrap pairs by their story unit(s), including dyadic negative pairs."""
    labels, scores = _validate_binary_scores(y_true, y_score)
    if len(story_groups) != len(labels):
        raise ValueError("story_groups must contain one story-group ID per pair")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    pair_groups = []
    story_ids = set()
    for group in story_groups:
        if isinstance(group, str):
            if not group:
                raise ValueError("story-group IDs must not be empty")
            endpoints = (group, group)
        elif len(group) == 2 and all(isinstance(item, str) and item for item in group):
            endpoints = tuple(group)
        else:
            raise ValueError("each pair needs one story ID or a two-story tuple")
        pair_groups.append(endpoints)
        story_ids.update(endpoints)
    if not story_ids:
        raise ValueError("story bootstrap requires at least one story group")

    rng = random.Random(seed)
    groups = sorted(story_ids)
    samples: dict[str, list[float]] = {
        "precision": [],
        "recall": [],
        "f1": [],
        "average_precision": [],
    }
    for _ in range(n_bootstrap):
        counts = Counter(rng.choices(groups, k=len(groups)))
        indices = []
        for index, (first_story, second_story) in enumerate(pair_groups):
            # A cross-story negative appears once for each sampled copy of both endpoints.
            copies = (
                counts[first_story]
                if first_story == second_story
                else counts[first_story] * counts[second_story]
            )
            indices.extend([index] * copies)
        if not indices:
            continue
        result = pair_metrics(
            [labels[index] for index in indices],
            [scores[index] for index in indices],
            threshold,
        )
        for metric in samples:
            samples[metric].append(result[metric])
    if not samples["f1"]:
        raise ValueError("story bootstrap produced no valid samples")
    return {
        f"{metric}_ci": _percentile_interval(values)
        for metric, values in samples.items()
    } | {
        "n": len(labels),
        "n_stories": len(groups),
        "n_bootstrap_valid": len(samples["f1"]),
    }


def bootstrap_average_precision_difference_by_story(
    y_true: Sequence[int],
    reference_scores: Sequence[float],
    comparison_scores: Sequence[float],
    story_groups: Sequence[str | tuple[str, str]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Bootstrap paired AP differences while resampling the same story units."""
    labels, reference = _validate_binary_scores(y_true, reference_scores)
    _, comparison = _validate_binary_scores(y_true, comparison_scores)
    if len(story_groups) != len(labels):
        raise ValueError("story_groups must contain one story-group ID per pair")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    pair_groups = []
    story_ids = set()
    for group in story_groups:
        if isinstance(group, str):
            endpoints = (group, group)
        elif len(group) == 2 and all(isinstance(item, str) and item for item in group):
            endpoints = tuple(group)
        else:
            raise ValueError("each pair needs one story ID or a two-story tuple")
        pair_groups.append(endpoints)
        story_ids.update(endpoints)
    if not story_ids:
        raise ValueError("story bootstrap requires at least one story group")

    rng = random.Random(seed)
    groups = sorted(story_ids)
    differences = []
    for _ in range(n_bootstrap):
        counts = Counter(rng.choices(groups, k=len(groups)))
        indices = []
        for index, (first_story, second_story) in enumerate(pair_groups):
            copies = (
                counts[first_story]
                if first_story == second_story
                else counts[first_story] * counts[second_story]
            )
            indices.extend([index] * copies)
        if not indices:
            continue
        sampled_labels = [labels[index] for index in indices]
        if len(set(sampled_labels)) < 2:
            continue
        reference_ap = pair_metrics(
            sampled_labels,
            [reference[index] for index in indices],
        )["average_precision"]
        comparison_ap = pair_metrics(
            sampled_labels,
            [comparison[index] for index in indices],
        )["average_precision"]
        differences.append(comparison_ap - reference_ap)
    if not differences:
        raise ValueError("story bootstrap produced no valid AP difference samples")
    observed_difference = (
        pair_metrics(labels, comparison)["average_precision"]
        - pair_metrics(labels, reference)["average_precision"]
    )
    return {
        "average_precision_difference": observed_difference,
        "ci_95": _percentile_interval(differences),
        "n": len(labels),
        "n_stories": len(groups),
        "n_bootstrap_valid": len(differences),
    }


def bootstrap_clusters_by_story(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
    story_groups: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    if len(y_true) != len(y_pred) or len(y_true) != len(story_groups):
        raise ValueError("labels and story_groups must have the same length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    """Bootstrap cluster metrics over blocks of whole stories.

    Resampling single stories loses errors that span two stories: a predicted cluster that
    merges stories A and B only counts as an error when a resample happens to draw both, and
    duplicated copies of a story merge into one larger, trivially correct cluster. Both bias
    pair-counting metrics such as ARI upward. Instead, the resampling unit is a connected
    component of stories joined by any shared predicted cluster, and every drawn copy is tagged
    so it is scored as an independent replicate.
    """
    if len(y_true) != len(y_pred) or len(y_true) != len(story_groups):
        raise ValueError("labels and story_groups must have the same length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if not story_groups:
        raise ValueError("story bootstrap requires at least one story group")

    parent = list(range(len(y_true)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_index: dict[tuple[str, Hashable], int] = {}
    for index in range(len(y_true)):
        for key in (
            ("story", story_groups[index]),
            ("true", y_true[index]),
            ("pred", y_pred[index]),
        ):
            other = first_index.setdefault(key, index)
            root, other_root = find(index), find(other)
            if root != other_root:
                parent[max(root, other_root)] = min(root, other_root)
    unit_indices: dict[int, list[int]] = defaultdict(list)
    for index in range(len(y_true)):
        unit_indices[find(index)].append(index)
    units = [unit_indices[root] for root in sorted(unit_indices)]

    rng = random.Random(seed)
    samples = {
        metric: []
        for metric in ("b_cubed_precision", "b_cubed_recall", "b_cubed_f1", "ari", "v_measure")
    }
    for _ in range(n_bootstrap):
        sampled_true: list[tuple[Hashable, int]] = []
        sampled_pred: list[tuple[Hashable, int]] = []
        for draw, unit in enumerate(rng.choices(units, k=len(units))):
            for index in unit:
                sampled_true.append((y_true[index], draw))
                sampled_pred.append((y_pred[index], draw))
        result = cluster_metrics(sampled_true, sampled_pred)
        for metric in samples:
            samples[metric].append(float(result[metric]))
    return {
        f"{metric}_ci": _percentile_interval(values)
        for metric, values in samples.items()
    } | {
        "n": len(y_true),
        "n_stories": len(set(story_groups)),
        "n_resampling_units": len(units),
    }


def raw_ranking_report(
    y_true: Sequence[int],
    raw_scores: dict[str, Sequence[float]],
    cosine_scores: Sequence[float],
    story_groups: Sequence[str | tuple[str, str]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Rank pairs by uncalibrated scores and compare each method with cosine.

    Isotonic calibration maps many scores to one level. Those ties lower average precision
    without the model ranking pairs any worse, so ranking is also reported before calibration.
    """
    report = {}
    for name, values in raw_scores.items():
        scores = [float(value) for value in values]
        metrics = pair_metrics(y_true, scores)
        intervals = bootstrap_by_story(
            y_true, scores, story_groups, n_bootstrap=n_bootstrap, seed=seed
        )
        report[name] = {
            "average_precision": metrics["average_precision"],
            "ci_95": intervals["average_precision_ci"],
            "pr_curve": metrics["pr_curve"],
            "n": metrics["n"],
            "difference_vs_cosine": bootstrap_average_precision_difference_by_story(
                y_true, cosine_scores, scores, story_groups, n_bootstrap=n_bootstrap, seed=seed
            ),
        }
    return report
