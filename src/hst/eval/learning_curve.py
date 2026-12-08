"""Label-efficiency experiments comparing random and uncertainty story sampling."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from hst.config import SEED


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def learning_curve_experiment(
    features: np.ndarray,
    labels: Sequence[int],
    pairs: Sequence[dict[str, Any]],
    story_by_headline: dict[str, str],
    *,
    fractions: Sequence[float] = (0.10, 0.25, 0.50, 1.00),
    repeats: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train a logistic model on story-disjoint subsets and report repeated PR-AUC."""
    matrix = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or len(matrix) != len(y) or len(pairs) != len(y):
        raise ValueError("features, labels, and pairs must have matching rows")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if any(fraction <= 0 or fraction > 1 for fraction in fractions):
        raise ValueError("fractions must be in (0, 1]")

    stories = sorted(set(story_by_headline.values()))
    story_pairs: dict[str, list[int]] = {story: [] for story in stories}
    for index, pair in enumerate(pairs):
        try:
            first = story_by_headline[pair["a_id"]]
            second = story_by_headline[pair["b_id"]]
        except KeyError as error:
            raise ValueError(f"pair references an unknown headline: {error.args[0]}") from error
        if first == second:
            story_pairs[first].append(index)
        else:
            story_pairs[first].append(index)
            story_pairs[second].append(index)

    def evaluate_subset(story_ids: set[str], repeat_seed: int) -> tuple[float, list[float]]:
        train_indices = sorted({
            index
            for story in story_ids
            for index in story_pairs.get(story, [])
        })
        test_indices = sorted(set(range(len(y))) - set(train_indices))
        if not train_indices or not test_indices:
            if not train_indices:
                raise ValueError("learning curve subset is empty")
            test_indices = train_indices
        if len(np.unique(y[train_indices])) < 2:
            return 0.0, []
        if len(np.unique(y[test_indices])) < 2:
            return 0.0, []
        scaler = StandardScaler()
        train_x = scaler.fit_transform(matrix[train_indices])
        test_x = scaler.transform(matrix[test_indices])
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=repeat_seed,
        )
        model.fit(train_x, y[train_indices])
        scores = model.predict_proba(test_x)[:, 1]
        return float(average_precision_score(y[test_indices], scores)), scores.tolist()

    def uncertainty_subset(count: int, repeat_seed: int) -> set[str]:
        rng = random.Random(repeat_seed)
        shuffled = stories[:]
        rng.shuffle(shuffled)
        initial_count = max(1, min(count, round(len(stories) * 0.10)))
        selected = set(shuffled[:initial_count])
        while len(selected) < count:
            train_indices = sorted({
                index
                for story in selected
                for index in story_pairs.get(story, [])
            })
            if len(np.unique(y[train_indices])) < 2:
                break
            scaler = StandardScaler()
            train_x = scaler.fit_transform(matrix[train_indices])
            model = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=repeat_seed,
            )
            model.fit(train_x, y[train_indices])
            candidates = []
            for story in stories:
                if story in selected:
                    continue
                indices = story_pairs.get(story, [])
                if not indices:
                    continue
                scores = model.predict_proba(
                    scaler.transform(matrix[indices])
                )[:, 1]
                uncertainty = float(np.mean(np.abs(scores - 0.5)))
                candidates.append((uncertainty, story))
            if not candidates:
                break
            candidates.sort(key=lambda item: (item[0], item[1]))
            selected.add(candidates[0][1])
        return selected

    report: dict[str, Any] = {
        "fractions": list(fractions),
        "repeats": repeats,
        "seed": seed,
        "random": {},
        "uncertainty": {},
        "metric": "average_precision",
    }
    for sampling in ("random", "uncertainty"):
        sampling_result = {}
        for fraction in fractions:
            repeat_scores = []
            for repeat in range(repeats):
                rng = random.Random(seed + repeat)
                shuffled = stories[:]
                rng.shuffle(shuffled)
                count = max(1, round(len(stories) * float(fraction)))
                count = min(len(stories), count)
                if sampling == "random":
                    selected = set(shuffled[:count])
                else:
                    selected = uncertainty_subset(count, seed + repeat)
                repeat_scores.append(evaluate_subset(selected, seed + repeat)[0])
            sampling_result[str(fraction)] = {
                "value": float(np.mean(repeat_scores)),
                "ci_95": [
                    _percentile(repeat_scores, 0.025),
                    _percentile(repeat_scores, 0.975),
                ],
                "n_repeats": repeats,
            }
        report[sampling] = sampling_result
    return report
