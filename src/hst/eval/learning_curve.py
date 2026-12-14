"""Label-efficiency experiments with pair and story-disjoint evaluation."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from hst.config import SEED
from hst.models.gbm import train_fixed_lightgbm, train_logistic


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _indices_for_stories(
    endpoints: Sequence[tuple[str, str]],
    stories: set[str],
) -> list[int]:
    return [
        index
        for index, (first, second) in enumerate(endpoints)
        if first in stories and second in stories
    ]


def learning_curve_experiment(
    features: np.ndarray | None,
    labels: Sequence[int],
    pairs: Sequence[dict[str, Any]],
    story_by_headline: dict[str, str],
    *,
    feature_factory: Callable[[Sequence[int]], np.ndarray] | None = None,
    classifier: str = "logistic_regression",
    fractions: Sequence[float] = (0.10, 0.25, 0.50, 1.00),
    repeats: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compare random and uncertainty-selected training stories on held-out stories.

    Cross-story pairs are used only when both endpoint stories belong to the same
    partition. Pairs crossing a partition boundary are excluded from that repeat.
    """
    matrix = None if features is None else np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if (
        (matrix is not None and (matrix.ndim != 2 or len(matrix) != len(y)))
        or (matrix is None and feature_factory is None)
        or len(pairs) != len(y)
    ):
        raise ValueError("features, labels, and pairs must have matching rows")
    if matrix is not None and not np.isfinite(matrix).all():
        raise ValueError("features must be finite")
    if classifier not in {"logistic_regression", "lightgbm"}:
        raise ValueError("classifier must be logistic_regression or lightgbm")
    expected_width = matrix.shape[1] if matrix is not None else None

    def features_for_training(train_indices: list[int]) -> np.ndarray:
        nonlocal expected_width
        if feature_factory is None:
            if matrix is None:
                raise ValueError("features or a feature factory is required")
            return matrix
        training_matrix = np.asarray(feature_factory(train_indices), dtype=np.float64)
        if (
            training_matrix.ndim != 2
            or len(training_matrix) != len(y)
            or not np.isfinite(training_matrix).all()
        ):
            raise ValueError("feature factory must return a finite matrix for every pair")
        if expected_width is None:
            expected_width = training_matrix.shape[1]
        elif training_matrix.shape[1] != expected_width:
            raise ValueError("feature factory changed feature width between training subsets")
        return training_matrix
    if len(y) == 0 or len(np.unique(y)) != 2:
        raise ValueError("learning curve requires both pair classes")
    if repeats < 2:
        raise ValueError("learning curve requires at least two repeats")
    if not fractions or any(fraction <= 0 or fraction > 1 for fraction in fractions):
        raise ValueError("fractions must be in (0, 1]")

    endpoints: list[tuple[str, str]] = []
    for pair in pairs:
        try:
            endpoints.append((
                story_by_headline[pair["a_id"]],
                story_by_headline[pair["b_id"]],
            ))
        except KeyError as error:
            raise ValueError(f"pair has no story assignment: {error.args[0]}") from error
    stories = sorted({story for endpoints in endpoints for story in endpoints})
    if len(stories) < 5:
        raise ValueError("learning curve needs at least five labeled stories")

    def fit_model(train_indices: list[int], all_features: np.ndarray, random_state: int):
        if not train_indices or len(np.unique(y[train_indices])) < 2:
            raise ValueError("training subset must contain both pair classes")
        if classifier == "lightgbm":
            model = train_fixed_lightgbm(
                all_features[train_indices],
                y[train_indices],
                seed=random_state,
            )
        else:
            model = train_logistic(
                all_features[train_indices],
                y[train_indices],
                class_weight="balanced",
            )
        return model

    def evaluate(
        train_stories: set[str],
        test_stories: set[str],
        repeat_seed: int,
    ) -> tuple[float, int, int, int]:
        train_indices = _indices_for_stories(endpoints, train_stories)
        test_indices = _indices_for_stories(endpoints, test_stories)
        if not test_indices or len(np.unique(y[test_indices])) < 2:
            raise ValueError("held-out stories must contain both pair classes")
        all_features = features_for_training(train_indices)
        model = fit_model(train_indices, all_features, repeat_seed)
        scores = model.predict_proba(all_features[test_indices])
        return (
            float(average_precision_score(y[test_indices], scores)),
            len(train_stories),
            len(train_indices),
            len(test_indices),
        )

    def ensure_trainable(
        selected: set[str],
        candidates: list[str],
        repeat_seed: int,
    ) -> set[str]:
        remaining = [story for story in candidates if story not in selected]
        while True:
            train_indices = _indices_for_stories(endpoints, selected)
            if train_indices and len(np.unique(y[train_indices])) == 2:
                return selected
            if not remaining:
                raise ValueError("selected stories cannot provide both pair classes")
            selected.add(remaining.pop(0))

    def uncertainty_order(train_pool: list[str], repeat_seed: int) -> list[str]:
        rng = random.Random(repeat_seed)
        shuffled = train_pool[:]
        rng.shuffle(shuffled)
        warm_start = min(len(train_pool), max(2, round(len(train_pool) * 0.10)))
        selected = ensure_trainable(set(shuffled[:warm_start]), shuffled, repeat_seed)
        train_indices = _indices_for_stories(endpoints, selected)
        all_features = features_for_training(train_indices)
        model = fit_model(train_indices, all_features, repeat_seed)
        train_pool_set = set(train_pool)
        candidate_indices = [
            index
            for index, (first, second) in enumerate(endpoints)
            if first in train_pool_set
            and second in train_pool_set
            and (first not in selected or second not in selected)
        ]
        uncertainties: dict[str, list[float]] = {
            story: [] for story in train_pool if story not in selected
        }
        if candidate_indices:
            probabilities = model.predict_proba(all_features[candidate_indices])
            for index, probability in zip(candidate_indices, probabilities, strict=True):
                distance = abs(float(probability) - 0.5)
                first, second = endpoints[index]
                if first in uncertainties:
                    uncertainties[first].append(distance)
                if second != first and second in uncertainties:
                    uncertainties[second].append(distance)
        ranked = sorted(
            (
                (float(np.mean(values)), story)
                for story, values in uncertainties.items()
                if values
            ),
            key=lambda item: (item[0], item[1]),
        )
        order = [story for story in shuffled if story in selected]
        order.extend(story for _, story in ranked)
        used = set(order)
        order.extend(story for story in shuffled if story not in used)
        return order

    report: dict[str, Any] = {
        "fractions": [float(fraction) for fraction in fractions],
        "repeats": repeats,
        "seed": seed,
        "random": {},
        "uncertainty": {},
        "metric": "average_precision",
        "interval_method": "percentile_across_story-disjoint_repeats",
        "repeat_partitions": [],
        "classifier": classifier,
    }
    repeat_splits = []
    for repeat in range(repeats):
        rng = random.Random(seed + repeat)
        shuffled = stories[:]
        rng.shuffle(shuffled)
        test_count = min(len(stories) - 3, max(2, round(len(stories) * 0.20)))
        test_stories = set(shuffled[:test_count])
        train_pool = shuffled[test_count:]
        test_indices = _indices_for_stories(endpoints, test_stories)
        if len(np.unique(y[test_indices])) < 2:
            raise ValueError(
                f"repeat {repeat} held-out stories do not contain both pair classes"
            )
        train_pool_indices = _indices_for_stories(endpoints, set(train_pool))
        repeat_splits.append((train_pool, test_stories))
        report["repeat_partitions"].append({
            "repeat": repeat,
            "training_pool_stories": len(train_pool),
            "test_stories": len(test_stories),
            "train_test_story_overlap": len(set(train_pool) & test_stories),
            "training_pool_pairs": len(train_pool_indices),
            "test_pairs": len(test_indices),
            "cross_partition_pairs_excluded": (
                len(pairs) - len(train_pool_indices) - len(test_indices)
            ),
        })
    uncertainty_orders = [
        uncertainty_order(train_pool, seed + repeat)
        for repeat, (train_pool, _test_stories) in enumerate(repeat_splits)
    ]

    for sampling in ("random", "uncertainty"):
        sampling_result = {}
        for fraction in fractions:
            repeat_scores = []
            train_story_counts = []
            train_pair_counts = []
            test_pair_counts = []
            for repeat, (train_pool, test_stories) in enumerate(repeat_splits):
                target_count = min(
                    len(train_pool),
                    max(2, round(len(train_pool) * float(fraction))),
                )
                rng = random.Random(seed + repeat)
                if sampling == "random":
                    shuffled = train_pool[:]
                    rng.shuffle(shuffled)
                    selected = ensure_trainable(
                        set(shuffled[:target_count]),
                        shuffled,
                        seed + repeat,
                    )
                else:
                    order = uncertainty_orders[repeat]
                    selected = ensure_trainable(
                        set(order[:target_count]),
                        order,
                        seed + repeat,
                    )
                score, used_stories, n_train_pairs, n_test_pairs = evaluate(
                    selected,
                    test_stories,
                    seed + repeat,
                )
                repeat_scores.append(score)
                train_story_counts.append(used_stories)
                train_pair_counts.append(n_train_pairs)
                test_pair_counts.append(n_test_pairs)
            sampling_result[str(float(fraction))] = {
                "value": float(np.mean(repeat_scores)),
                "ci_95": [
                    _percentile(repeat_scores, 0.025),
                    _percentile(repeat_scores, 0.975),
                ],
                "n_repeats": repeats,
                "mean_training_stories": float(np.mean(train_story_counts)),
                "mean_training_pairs": float(np.mean(train_pair_counts)),
                "mean_test_pairs": float(np.mean(test_pair_counts)),
            }
        report[sampling] = sampling_result
    return report
