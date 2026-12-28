"""Leakage-aware supervised comparisons across labeled news weeks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from hst.eval.drift import drift_metrics, paired_average_precision_difference
from hst.models.gbm import train_fixed_lightgbm


def temporal_drift_experiment(
    pairs: Sequence[dict[str, Any]],
    week_by_pair: dict[str, str],
    story_pairs_by_id: dict[str, tuple[str, str]],
    feature_factory: Callable[[Sequence[int]], np.ndarray],
    *,
    rolling_weeks: int = 2,
    n_bootstrap: int = 1000,
    seed: int = 1337,
    baseline_scores: Sequence[float] | None = None,
    baseline_name: str = "cosine",
    evaluation_sampling: str | None = "random",
) -> dict[str, Any]:
    """Compare frozen, rolling, and expanding models on random weekly audits.

    When ``baseline_scores`` (one untrained score per pair, such as the live cosine baseline)
    are given, the baseline is scored on the same weekly audits and every protocol week also
    reports its paired PR-AUC difference from the baseline. ``evaluation_sampling`` limits each
    week's test pairs to that sampling arm; ``None`` evaluates every labeled pair (gold weeks).
    """
    if rolling_weeks < 1:
        raise ValueError("rolling_weeks must be positive")
    if baseline_scores is not None:
        baseline_array = np.asarray(baseline_scores, dtype=np.float64)
        if baseline_array.shape != (len(pairs),) or not np.isfinite(baseline_array).all():
            raise ValueError("baseline scores must be one finite score per pair")
    pair_ids = [str(pair["pair_id"]) for pair in pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("temporal pair IDs must be unique")
    if set(pair_ids) != set(week_by_pair):
        raise ValueError("week assignments must exactly match temporal pair IDs")
    if set(pair_ids) != set(story_pairs_by_id):
        raise ValueError("story-pair assignments must exactly match temporal pair IDs")

    labels = np.asarray([int(pair["label"]) for pair in pairs], dtype=np.int64)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("temporal labels must be binary")

    weeks = sorted(set(week_by_pair.values()))
    protocols: dict[str, dict[str, Any]] = {
        name: {"weeks": {}, "training_windows": {}}
        for name in ("frozen", "rolling", "expanding")
    }
    skipped: list[dict[str, str]] = []
    baseline_weeks: dict[str, dict[str, Any]] = {}
    if len(weeks) < 2:
        insufficient = {
            "model_version": "phase8-temporal-drift-v1",
            "status": "insufficient_labeled_weeks",
            "evaluation_sampling": evaluation_sampling or "all",
            "rolling_weeks": rolling_weeks,
            "n_weeks": len(weeks),
            "protocols": protocols,
            "skipped": [{
                "week": weeks[0] if weeks else "",
                "protocol": "all",
                "reason": "at least two labeled weeks are required",
            }],
        }
        if baseline_scores is not None:
            insufficient["baseline"] = {"name": baseline_name, "weeks": {}}
        return insufficient

    for week_index, test_week in enumerate(weeks):
        test_indices = [
            index
            for index, pair in enumerate(pairs)
            if week_by_pair[str(pair["pair_id"])] == test_week
            and (evaluation_sampling is None or pair.get("sampling") == evaluation_sampling)
            and not pair.get("ambiguous", False)
            and pair.get("label_source") != "weak"
        ]
        if not test_indices:
            skipped.append({
                "week": test_week,
                "protocol": "all",
                "reason": "no non-ambiguous evaluation labels",
            })
            continue
        test_labels = labels[test_indices]
        if len(np.unique(test_labels)) < 2:
            skipped.append({
                "week": test_week,
                "protocol": "all",
                "reason": "evaluation labels do not contain both pair classes",
            })
            continue

        story_pairs = [
            story_pairs_by_id[str(pairs[index]["pair_id"])] for index in test_indices
        ]
        if baseline_scores is not None:
            baseline_weeks[test_week] = {
                "scores": baseline_array[test_indices].tolist(),
                "labels": test_labels.tolist(),
                "story_pairs": story_pairs,
            }

        test_headlines = {
            str(pairs[index][endpoint])
            for index in test_indices
            for endpoint in ("a_id", "b_id")
        }
        test_stories = {
            story_id
            for index in test_indices
            for story_id in story_pairs_by_id[str(pairs[index]["pair_id"])]
        }
        prior_weeks = weeks[:week_index]
        if not prior_weeks:
            skipped.append({
                "week": test_week,
                "protocol": "all",
                "reason": "no earlier labeled training week",
            })
            continue
        train_week_sets = {
            "frozen": prior_weeks[:1],
            "rolling": prior_weeks[-rolling_weeks:],
            "expanding": prior_weeks,
        }

        for protocol, train_weeks in train_week_sets.items():
            train_week_set = set(train_weeks)
            train_indices = [
                index
                for index, pair in enumerate(pairs)
                if week_by_pair[str(pair["pair_id"])] in train_week_set
                and not pair.get("ambiguous", False)
                and pair.get("label_source") != "weak"
                and str(pair["a_id"]) not in test_headlines
                and str(pair["b_id"]) not in test_headlines
                and not (
                    set(story_pairs_by_id[str(pair["pair_id"])]) & test_stories
                )
            ]
            protocols[protocol]["training_windows"][test_week] = train_weeks
            if not train_indices or len(np.unique(labels[train_indices])) < 2:
                skipped.append({
                    "week": test_week,
                    "protocol": protocol,
                    "reason": "prior leakage-free training data lacks both pair classes",
                })
                continue

            matrix = np.asarray(feature_factory(train_indices), dtype=np.float64)
            if (
                matrix.ndim != 2
                or len(matrix) != len(pairs)
                or matrix.shape[1] == 0
                or not np.isfinite(matrix).all()
            ):
                raise ValueError(
                    "feature factory must return a finite non-empty matrix for every pair"
                )
            model = train_fixed_lightgbm(
                matrix[train_indices],
                labels[train_indices],
                seed=seed + week_index,
            )
            scores = model.predict_proba(matrix[test_indices]).tolist()
            protocol_rows = protocols[protocol]["weeks"]
            protocol_rows[test_week] = {
                "scores": scores,
                "labels": test_labels.tolist(),
                "story_pairs": story_pairs,
                "n_training_pairs": len(train_indices),
                "training_weeks": train_weeks,
            }

    for protocol, report in protocols.items():
        scored_weeks = report["weeks"]
        if scored_weeks:
            result = drift_metrics(
                {week: row["scores"] for week, row in scored_weeks.items()},
                {week: row["labels"] for week, row in scored_weeks.items()},
                {week: row["story_pairs"] for week, row in scored_weeks.items()},
                n_bootstrap=n_bootstrap,
                seed=seed,
                model_version=f"phase8-{protocol}-lightgbm-v1",
            )
            for week, metrics in result["weeks"].items():
                metrics["n_training_pairs"] = scored_weeks[week]["n_training_pairs"]
                metrics["training_weeks"] = scored_weeks[week]["training_weeks"]
                if baseline_scores is not None:
                    metrics[f"difference_vs_{baseline_name}"] = (
                        paired_average_precision_difference(
                            scored_weeks[week]["scores"],
                            baseline_weeks[week]["scores"],
                            scored_weeks[week]["labels"],
                            scored_weeks[week]["story_pairs"],
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                    )
            report["weeks"] = result["weeks"]
            report["n_pairs"] = result["n"]
            report["interval_method"] = result["interval_method"]
        else:
            report["n_pairs"] = 0
            report["interval_method"] = "story_bootstrap"

    output = {
        "model_version": "phase8-temporal-drift-v1",
        "status": (
            "computed"
            if any(report["weeks"] for report in protocols.values())
            else "insufficient_labeled_weeks"
        ),
        "evaluation_sampling": evaluation_sampling or "all",
        "rolling_weeks": rolling_weeks,
        "n_weeks": len(weeks),
        "protocols": protocols,
        "skipped": skipped,
    }
    if baseline_scores is not None:
        output["baseline"] = {
            "name": baseline_name,
            "weeks": (
                drift_metrics(
                    {week: row["scores"] for week, row in baseline_weeks.items()},
                    {week: row["labels"] for week, row in baseline_weeks.items()},
                    {week: row["story_pairs"] for week, row in baseline_weeks.items()},
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    model_version=f"phase8-{baseline_name}-baseline-v1",
                )["weeks"]
                if baseline_weeks
                else {}
            ),
        }
    return output
