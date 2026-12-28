"""Leakage-aware Phase 4 model fitting and pair-level evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hst.eval.metrics import (
    bootstrap_average_precision_difference_by_story,
    bootstrap_by_story,
    pair_metrics,
)
from hst.eval.splits import group_split
from hst.features import FEATURE_GROUPS, FEATURE_NAMES, PairFeatureExtractor
from hst.models.baseline import tune_cosine_threshold
from hst.models.calibrate import fit_calibrator
from hst.models.gbm import (
    LightGBMPairModel,
    search_lightgbm,
    train_logistic,
)


def validate_pair_partitions(
    pairs_by_id: Mapping[str, Mapping[str, Any]],
    split_payload: Mapping[str, Any],
    story_by_headline: Mapping[str, str],
) -> None:
    """Reject stale, overlapping, incomplete, or story-leaking fixed splits."""

    def validate(
        name: str,
        partition_ids: Mapping[str, Sequence[str]],
        story_assignment: Mapping[str, str],
        valid_assignments: set[str],
    ) -> None:
        flattened = [
            pair_id
            for ids in partition_ids.values()
            for pair_id in ids
        ]
        if len(flattened) != len(set(flattened)):
            raise ValueError(f"{name} split contains duplicate pair IDs")
        if set(flattened) != set(pairs_by_id):
            raise ValueError(f"{name} split does not partition the current gold pairs")
        if set(story_assignment.values()) - valid_assignments:
            raise ValueError(f"{name} split has an unknown story assignment")

        pair_partition = {
            pair_id: partition
            for partition, ids in partition_ids.items()
            for pair_id in ids
        }
        for pair_id, pair in pairs_by_id.items():
            try:
                first = story_assignment[story_by_headline[pair["a_id"]]]
                second = story_assignment[story_by_headline[pair["b_id"]]]
            except KeyError as error:
                raise ValueError(
                    f"{name} split cannot assign pair endpoint {error.args[0]}"
                ) from error
            expected = first if first == second and first != "excluded" else "excluded"
            if pair_partition[pair_id] != expected:
                raise ValueError(
                    f"{name} split leaks or misassigns pair {pair_id}"
                )

    group = split_payload["group"]
    validate(
        "group",
        {
            "train": group["train_pair_ids"],
            "validation": group["validation_pair_ids"],
            "test": group["test_pair_ids"],
            "excluded": group["excluded_pair_ids"],
        },
        group["story_assignment"],
        {"train", "validation", "test"},
    )
    temporal = split_payload["temporal"]
    validate(
        "temporal",
        {
            "train": temporal["train_pair_ids"],
            "test": temporal["test_pair_ids"],
            "excluded": temporal["excluded_pair_ids"],
        },
        temporal["story_assignment"],
        {"train", "test", "excluded"},
    )


def _story_groups(
    pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
) -> list[str | tuple[str, str]]:
    groups = []
    for pair in pairs:
        first = story_by_headline[pair["a_id"]]
        second = story_by_headline[pair["b_id"]]
        groups.append(first if first == second else tuple(sorted((first, second))))
    return groups


def _cosine_scores(
    pairs: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, Sequence[float]],
) -> list[float]:
    from hst.features import cosine_similarity

    return [
        (cosine_similarity(embeddings[pair["a_id"]], embeddings[pair["b_id"]]) + 1.0) / 2.0
        for pair in pairs
    ]


def metric_report(
    labels: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[str | tuple[str, str]],
    threshold: float,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    metrics = pair_metrics(labels, scores, threshold)
    intervals = bootstrap_by_story(
        labels,
        scores,
        groups,
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return {
        **metrics,
        "decision_threshold": float(threshold),
        "ci_95": {
            "precision": intervals["precision_ci"],
            "recall": intervals["recall_ci"],
            "f1": intervals["f1_ci"],
            "average_precision": intervals["average_precision_ci"],
        },
        "bootstrap_n_stories": intervals["n_stories"],
        "bootstrap_valid_replicates": intervals["n_bootstrap_valid"],
    }


def fit_and_evaluate_split(
    train_pairs: list[dict[str, Any]],
    validation_pairs: list[dict[str, Any]],
    evaluation_pairs: list[dict[str, Any]],
    headlines: dict[str, dict[str, Any]],
    story_by_headline: dict[str, str],
    minilm_embeddings: Mapping[str, Sequence[float]],
    secondary_embeddings: Mapping[str, Sequence[float]],
    *,
    n_trials: int,
    n_bootstrap: int,
    seed: int = 1337,
) -> dict[str, Any]:
    if not train_pairs or not validation_pairs or not evaluation_pairs:
        raise ValueError("train, validation, and evaluation partitions must be non-empty")
    training_headline_ids = {
        headline_id
        for pair in train_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }
    extractor = PairFeatureExtractor(
        training_headline_ids,
        headlines,
        train_pairs,
    )

    def feature_matrix(pairs: Sequence[dict[str, Any]]) -> np.ndarray:
        return extractor.matrix(
            pairs,
            minilm_embeddings=minilm_embeddings,
            secondary_embeddings=secondary_embeddings,
        )

    train_x = feature_matrix(train_pairs)
    validation_x = feature_matrix(validation_pairs)
    evaluation_x = feature_matrix(evaluation_pairs)
    train_y = [pair["label"] for pair in train_pairs]
    validation_y = [pair["label"] for pair in validation_pairs]
    evaluation_y = [pair["label"] for pair in evaluation_pairs]
    if len(set(train_y)) < 2:
        raise ValueError("training split must contain positive and negative pairs")
    if len(set(validation_y)) < 2:
        raise ValueError("validation split must contain positive and negative pairs")

    validation_cosine = _cosine_scores(validation_pairs, minilm_embeddings)
    evaluation_cosine = _cosine_scores(evaluation_pairs, minilm_embeddings)
    cosine_threshold, _ = tune_cosine_threshold(validation_y, validation_cosine)

    tfidf_index = FEATURE_NAMES.index("tfidf_cosine")
    validation_tfidf = validation_x[:, tfidf_index].tolist()
    evaluation_tfidf = evaluation_x[:, tfidf_index].tolist()
    tfidf_threshold, _ = tune_cosine_threshold(validation_y, validation_tfidf)

    logistic_models = {}
    logistic_validation = {}
    logistic_thresholds = {}
    for weight_name, class_weight in (("unweighted", None), ("balanced", "balanced")):
        model = train_logistic(train_x, train_y, class_weight=class_weight)
        validation_scores = model.predict_proba(validation_x).tolist()
        threshold, _ = tune_cosine_threshold(validation_y, validation_scores)
        logistic_models[weight_name] = model
        logistic_validation[weight_name] = validation_scores
        logistic_thresholds[weight_name] = threshold
    selected_logistic = max(
        logistic_models,
        key=lambda name: (
            pair_metrics(
                validation_y,
                logistic_validation[name],
                logistic_thresholds[name],
            )["f1"],
            name == "unweighted",
        ),
    )

    training_story_map = {
        headline_id: story_by_headline[headline_id]
        for headline_id in training_headline_ids
    }
    lightgbm_model, search_report = search_lightgbm(
        train_x,
        train_y,
        train_pairs,
        training_story_map,
        n_trials=n_trials,
        seed=seed,
    )
    raw_validation_gbm = lightgbm_model.predict_proba(validation_x).tolist()
    calibrator = fit_calibrator(validation_y, raw_validation_gbm)
    calibrated_validation_gbm = calibrator.predict(raw_validation_gbm).tolist()
    gbm_threshold, _ = tune_cosine_threshold(validation_y, calibrated_validation_gbm)

    raw_evaluation_gbm = lightgbm_model.predict_proba(evaluation_x).tolist()
    evaluation_scores = {
        "tuned_cosine_baseline": evaluation_cosine,
        "tfidf_baseline": evaluation_tfidf,
        "logistic_regression_unweighted": logistic_models[
            "unweighted"
        ].predict_proba(evaluation_x).tolist(),
        "logistic_regression_balanced": logistic_models[
            "balanced"
        ].predict_proba(evaluation_x).tolist(),
        "lightgbm_calibrated": calibrator.predict(raw_evaluation_gbm).tolist(),
    }
    thresholds = {
        "tuned_cosine_baseline": cosine_threshold,
        "tfidf_baseline": tfidf_threshold,
        "logistic_regression_unweighted": logistic_thresholds["unweighted"],
        "logistic_regression_balanced": logistic_thresholds["balanced"],
        "lightgbm_calibrated": gbm_threshold,
    }
    evaluation_groups = _story_groups(evaluation_pairs, story_by_headline)
    methods = {
        name: metric_report(
            evaluation_y,
            scores,
            evaluation_groups,
            thresholds[name],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for name, scores in evaluation_scores.items()
    }
    methods["logistic_regression"] = methods[
        f"logistic_regression_{selected_logistic}"
    ]
    return {
        "extractor": extractor,
        "train_x": train_x,
        "validation_x": validation_x,
        "evaluation_x": evaluation_x,
        "evaluation_y": evaluation_y,
        "evaluation_groups": evaluation_groups,
        "evaluation_scores": evaluation_scores,
        "evaluation_scores_raw_gbm": raw_evaluation_gbm,
        "thresholds": thresholds,
        "methods": methods,
        "selected_logistic": selected_logistic,
        "logistic_models": logistic_models,
        "lightgbm_model": lightgbm_model,
        "calibrator": calibrator,
        "search": search_report,
        "validation_y": validation_y,
        "validation_scores": {
            "cosine": validation_cosine,
            "tfidf": validation_tfidf,
            "lightgbm_raw": raw_validation_gbm,
            "lightgbm_calibrated": calibrated_validation_gbm,
            "logistic_unweighted": logistic_validation["unweighted"],
            "logistic_balanced": logistic_validation["balanced"],
        },
    }


def latest_week_evaluation(
    bundle: Mapping[str, Any],
    audit_pairs: Sequence[dict[str, Any]],
    story_by_headline: Mapping[str, str],
    minilm_embeddings: Mapping[str, Sequence[float]],
    secondary_embeddings: Mapping[str, Sequence[float]],
    *,
    week: str | None,
    n_bootstrap: int,
    seed: int = 1337,
) -> dict[str, Any]:
    """Score a fitted candidate and the cosine baseline on one week's random audit.

    The audit pairs must not have trained ``bundle``'s models. Reports each model's PR-AUC with
    a story-bootstrap interval and their paired difference on the same pairs.
    """
    from hst.eval.drift import drift_metrics, paired_average_precision_difference

    labels = [int(pair["label"]) for pair in audit_pairs]
    base = {"week": week, "n": len(labels), "n_positive": sum(labels)}
    if not audit_pairs or len(set(labels)) < 2:
        return {**base, "status": "skipped", "reason": "audit lacks both pair classes"}
    story_pairs = [
        (story_by_headline[pair["a_id"]], story_by_headline[pair["b_id"]])
        for pair in audit_pairs
    ]
    if len({story for pair in story_pairs for story in pair}) < 2:
        return {**base, "status": "skipped", "reason": "audit spans fewer than two stories"}
    features = bundle["extractor"].matrix(
        audit_pairs,
        minilm_embeddings=minilm_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    candidate = np.asarray(
        bundle["calibrator"].predict(bundle["lightgbm_model"].predict_proba(features)),
        dtype=np.float64,
    ).tolist()
    cosine = _cosine_scores(audit_pairs, minilm_embeddings)
    key = week or "latest"

    def weekly_ap(scores: list[float], version: str) -> dict[str, Any]:
        result = drift_metrics(
            {key: scores},
            {key: labels},
            {key: story_pairs},
            n_bootstrap=n_bootstrap,
            seed=seed,
            model_version=version,
        )["weeks"][key]
        return {name: result[name] for name in ("value", "ci_95", "n", "n_stories")}

    return {
        **base,
        "status": "computed",
        "evaluation_sampling": "random",
        "lightgbm_calibrated": weekly_ap(candidate, "candidate-lightgbm-calibrated"),
        "cosine_baseline": weekly_ap(cosine, "cosine-baseline"),
        "difference_vs_cosine": paired_average_precision_difference(
            candidate,
            cosine,
            labels,
            story_pairs,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }


def make_temporal_train_validation(
    pairs: list[dict[str, Any]],
    story_by_headline: dict[str, str],
    train_pair_ids: set[str],
    temporal_train_story_ids: set[str],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    temporal_training_pairs = [
        pair for pair in pairs if pair["pair_id"] in train_pair_ids
    ]
    temporal_story_map = {
        headline_id: story_id
        for headline_id, story_id in story_by_headline.items()
        if story_id in temporal_train_story_ids
    }
    split = group_split(
        temporal_training_pairs,
        temporal_story_map,
        test_fraction=0.2,
        seed=seed,
    )
    return split["train"], split["test"], split["excluded"]


def feature_ablation_report(
    full_scores: Sequence[float],
    labels: Sequence[int],
    groups: Sequence[str | tuple[str, str]],
    train_x: np.ndarray,
    evaluation_x: np.ndarray,
    train_y: Sequence[int],
    best_parameters: dict[str, Any],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    full_raw_scores = list(full_scores)
    report = {}
    for group_name, removed_features in FEATURE_GROUPS.items():
        kept_indices = [
            index
            for index, name in enumerate(FEATURE_NAMES)
            if name not in removed_features
        ]
        ablated_model = LightGBMPairModel(best_parameters).fit(
            train_x[:, kept_indices],
            train_y,
        )
        ablated_scores = ablated_model.predict_proba(
            evaluation_x[:, kept_indices]
        ).tolist()
        difference = bootstrap_average_precision_difference_by_story(
            labels,
            full_raw_scores,
            ablated_scores,
            groups,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        report[group_name] = {
            "removed_features": list(removed_features),
            "full_average_precision": pair_metrics(
                labels, full_raw_scores
            )["average_precision"],
            "ablated_average_precision": pair_metrics(
                labels, ablated_scores
            )["average_precision"],
            "change_vs_full": difference,
        }
    return report
