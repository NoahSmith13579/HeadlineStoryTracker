"""Split-safe Phase 5 model fitting and cluster-level comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from hst.eval.cluster import (
    CLUSTER_METHODS,
    evaluate_cluster_partition,
    evaluate_cluster_partition_strata,
    predict_cluster_labels,
    score_candidate_pairs,
    tune_cluster_threshold,
)
from hst.eval.metrics import cluster_metrics
from hst.eval.pair import make_temporal_train_validation, validate_pair_partitions
from hst.features import PairFeatureExtractor
from hst.models.calibrate import fit_calibrator
from hst.models.gbm import LightGBMPairModel


def _story_groups_for_candidates(
    candidates: Sequence[dict[str, Any]],
    story_by_headline: Mapping[str, str],
) -> set[str]:
    return {
        story_by_headline[headline_id]
        for pair in candidates
        for headline_id in (pair["a_id"], pair["b_id"])
    }


def _candidate_partition(
    all_candidates: Sequence[dict[str, Any]],
    story_by_headline: Mapping[str, str],
    assigned_stories: set[str],
    snapshot_ids: set[str],
) -> list[dict[str, Any]]:
    return [
        pair for pair in all_candidates
        if pair["a_id"] in snapshot_ids
        and pair["b_id"] in snapshot_ids
        and story_by_headline[pair["a_id"]] in assigned_stories
        and story_by_headline[pair["b_id"]] in assigned_stories
    ]


def _fit_gbm_scores(
    train_pairs: list[dict[str, Any]],
    validation_pairs: list[dict[str, Any]],
    validation_candidates: list[dict[str, Any]],
    evaluation_candidates: list[dict[str, Any]],
    headlines: dict[str, dict[str, Any]],
    primary_embeddings: Mapping[str, Sequence[float]],
    secondary_embeddings: Mapping[str, Sequence[float]],
    parameters: dict[str, Any],
    seed: int,
) -> tuple[list[float], list[float]]:
    if not train_pairs or not validation_pairs:
        raise ValueError("LightGBM clustering requires labeled train and validation pairs")
    training_ids = {
        headline_id
        for pair in train_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }
    extractor = PairFeatureExtractor(training_ids, headlines, train_pairs)
    train_x = extractor.matrix(
        train_pairs,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    validation_x = extractor.matrix(
        validation_pairs,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    validation_candidates_x = extractor.matrix(
        validation_candidates,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    evaluation_x = extractor.matrix(
        evaluation_candidates,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    labels = [int(pair["label"]) for pair in train_pairs]
    validation_labels = [int(pair["label"]) for pair in validation_pairs]
    if len(set(labels)) != 2 or len(set(validation_labels)) != 2:
        raise ValueError("LightGBM train and validation partitions need both pair classes")

    model_parameters = {
        **parameters,
        "seed": seed,
        "random_state": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
    }
    model = LightGBMPairModel(model_parameters).fit(train_x, labels)
    calibration_scores = model.predict_proba(validation_x)
    calibrator = fit_calibrator(validation_labels, calibration_scores)
    validation_probabilities = calibrator.predict(
        model.predict_proba(validation_candidates_x)
    ).tolist()
    evaluation_probabilities = calibrator.predict(
        model.predict_proba(evaluation_x)
    ).tolist()
    return validation_probabilities, evaluation_probabilities


def _evaluate_partition(
    *,
    name: str,
    ids: list[str],
    candidates: list[dict[str, Any]],
    true_labels: list[str],
    headlines: dict[str, dict[str, Any]],
    embeddings: np.ndarray,
    validation_ids: list[str],
    validation_candidates: list[dict[str, Any]],
    validation_labels: list[str],
    validation_headlines: dict[str, dict[str, Any]],
    validation_embeddings: np.ndarray,
    validation_gbm_scores: list[float],
    evaluation_gbm_scores: list[float],
    tfidf_vectorizer: TfidfVectorizer,
    n_bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    validation_scores = {
        method: score_candidate_pairs(
            method,
            validation_ids,
            validation_headlines,
            validation_candidates,
            learned_probabilities=(
                validation_gbm_scores
                if method.startswith("lightgbm_")
                else None
            ),
            tfidf_vectorizer=tfidf_vectorizer,
        )
        for method in CLUSTER_METHODS
        if method != "hdbscan"
    }
    evaluation_scores = {
        method: score_candidate_pairs(
            method,
            ids,
            headlines,
            candidates,
            learned_probabilities=(
                evaluation_gbm_scores
                if method.startswith("lightgbm_")
                else None
            ),
            tfidf_vectorizer=tfidf_vectorizer,
        )
        for method in CLUSTER_METHODS
        if method != "hdbscan"
    }
    validation_scores["hdbscan"] = validation_candidates
    evaluation_scores["hdbscan"] = candidates

    thresholds: dict[str, float] = {}
    validation_results: dict[str, Any] = {}
    for method in CLUSTER_METHODS:
        if method == "hdbscan":
            validation_prediction = predict_cluster_labels(
                method,
                validation_ids,
                validation_scores[method],
                0.0,
                embeddings=validation_embeddings,
            )
            validation_results[method] = {
                **evaluate_cluster_partition(
                    validation_labels,
                    validation_prediction,
                    story_groups=validation_labels,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                ),
                "threshold": None,
            }
            continue
        if method == "lightgbm_single":
            threshold = thresholds["lightgbm_average"]
            prediction = predict_cluster_labels(
                method,
                validation_ids,
                validation_scores[method],
                threshold,
            )
            validation_results[method] = {
                **cluster_metrics(validation_labels, prediction),
                "threshold": threshold,
                "threshold_source": "lightgbm_average_validation",
            }
            thresholds[method] = threshold
            continue
        tau, metrics = tune_cluster_threshold(
            method,
            validation_ids,
            validation_labels,
            validation_scores[method],
        )
        thresholds[method] = tau
        validation_results[method] = {**metrics, "threshold": tau}

    results: dict[str, Any] = {}
    for method in CLUSTER_METHODS:
        # The single-linkage demonstration uses the LightGBM threshold selected
        # on validation data; it does not receive a separate test-informed cut.
        threshold = (
            thresholds.get("lightgbm_average", 0.0)
            if method == "lightgbm_single"
            else thresholds.get(method, 0.0)
        )
        prediction = predict_cluster_labels(
            method,
            ids,
            evaluation_scores[method],
            threshold,
            embeddings=embeddings if method == "hdbscan" else None,
        )
        metrics = evaluate_cluster_partition(
            true_labels,
            prediction,
            story_groups=true_labels,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        metrics["threshold"] = None if method == "hdbscan" else threshold
        metrics["stratification"] = evaluate_cluster_partition_strata(
            ids,
            true_labels,
            prediction,
            headlines,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        results[method] = metrics
    return results, thresholds, {
        "split": name,
        "validation": validation_results,
    }


def evaluate_phase5(
    pairs: list[dict[str, Any]],
    stories: list[dict[str, Any]],
    snapshot: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    split_payload: dict[str, Any],
    model_card: dict[str, Any],
    primary_embeddings: Mapping[str, Sequence[float]],
    secondary_embeddings: Mapping[str, Sequence[float]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    headlines = {row["id"]: row for row in snapshot}
    story_by_headline = {
        headline_id: story["story_id"]
        for story in stories
        for headline_id in story["headline_ids"]
    }
    pairs_by_id = {pair["pair_id"]: pair for pair in pairs}
    validate_pair_partitions(pairs_by_id, split_payload, story_by_headline)
    parameters = model_card["training_protocol"]["selected_parameters"]
    methods = {}
    threshold_report = {}

    group = split_payload["group"]
    group_validation_story_ids = set(group["validation_story_ids"])
    group_test_story_ids = set(group["test_story_ids"])
    group_train_pairs = [pairs_by_id[pair_id] for pair_id in group["train_pair_ids"]]
    group_validation_pairs = [
        pairs_by_id[pair_id] for pair_id in group["validation_pair_ids"]
    ]
    group_validation_ids = [
        headline_id for headline_id in headlines
        if story_by_headline.get(headline_id) in group_validation_story_ids
    ]
    group_test_ids = [
        headline_id for headline_id in headlines
        if story_by_headline.get(headline_id) in group_test_story_ids
    ]
    group_validation_candidates = _candidate_partition(
        candidates,
        story_by_headline,
        group_validation_story_ids,
        set(group_validation_ids),
    )
    group_test_candidates = _candidate_partition(
        candidates,
        story_by_headline,
        group_test_story_ids,
        set(group_test_ids),
    )
    group_validation_y = [
        story_by_headline[headline_id] for headline_id in group_validation_ids
    ]
    group_test_y = [story_by_headline[headline_id] for headline_id in group_test_ids]
    group_train_headline_ids = {
        headline_id
        for pair in group_train_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }
    group_tfidf = TfidfVectorizer(lowercase=True).fit([
        headlines[headline_id]["title_clean"]
        for headline_id in sorted(group_train_headline_ids)
    ])
    group_validation_gbm, group_test_gbm = _fit_gbm_scores(
        group_train_pairs,
        group_validation_pairs,
        group_validation_candidates,
        group_test_candidates,
        headlines,
        primary_embeddings,
        secondary_embeddings,
        parameters,
        seed,
    )
    group_results, group_thresholds, group_validation_report = _evaluate_partition(
        name="group_test",
        ids=group_test_ids,
        candidates=group_test_candidates,
        true_labels=group_test_y,
        headlines=headlines,
        embeddings=np.asarray([primary_embeddings[item] for item in group_test_ids]),
        validation_ids=group_validation_ids,
        validation_candidates=group_validation_candidates,
        validation_labels=group_validation_y,
        validation_headlines=headlines,
        validation_embeddings=np.asarray([
            primary_embeddings[item] for item in group_validation_ids
        ]),
        validation_gbm_scores=group_validation_gbm,
        evaluation_gbm_scores=group_test_gbm,
        tfidf_vectorizer=group_tfidf,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    methods["group_test"] = group_results
    threshold_report["group_validation"] = group_thresholds

    temporal = split_payload["temporal"]
    temporal_train_story_ids = set(temporal["train_story_ids"])
    temporal_test_story_ids = set(temporal["test_story_ids"])
    temporal_train_ids = set(temporal["train_pair_ids"])
    temporal_train_pairs, temporal_validation_pairs, _excluded = (
        make_temporal_train_validation(
            pairs,
            story_by_headline,
            temporal_train_ids,
            temporal_train_story_ids,
            seed=seed,
        )
    )
    temporal_validation_story_ids = _story_groups_for_candidates(
        temporal_validation_pairs,
        story_by_headline,
    )
    temporal_validation_ids = [
        headline_id for headline_id in headlines
        if story_by_headline.get(headline_id) in temporal_validation_story_ids
    ]
    temporal_test_ids = [
        headline_id for headline_id in headlines
        if story_by_headline.get(headline_id) in temporal_test_story_ids
    ]
    temporal_validation_candidates = _candidate_partition(
        candidates,
        story_by_headline,
        temporal_validation_story_ids,
        set(temporal_validation_ids),
    )
    temporal_test_candidates = _candidate_partition(
        candidates,
        story_by_headline,
        temporal_test_story_ids,
        set(temporal_test_ids),
    )
    temporal_validation_y = [
        story_by_headline[item] for item in temporal_validation_ids
    ]
    temporal_test_y = [story_by_headline[item] for item in temporal_test_ids]
    temporal_train_headline_ids = {
        headline_id
        for pair in temporal_train_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }
    temporal_tfidf = TfidfVectorizer(lowercase=True).fit([
        headlines[headline_id]["title_clean"]
        for headline_id in sorted(temporal_train_headline_ids)
    ])
    temporal_validation_gbm, temporal_test_gbm = _fit_gbm_scores(
        temporal_train_pairs,
        temporal_validation_pairs,
        temporal_validation_candidates,
        temporal_test_candidates,
        headlines,
        primary_embeddings,
        secondary_embeddings,
        parameters,
        seed,
    )
    temporal_results, temporal_thresholds, temporal_validation_report = (
        _evaluate_partition(
            name="temporal_holdout",
            ids=temporal_test_ids,
            candidates=temporal_test_candidates,
            true_labels=temporal_test_y,
            headlines=headlines,
            embeddings=np.asarray([primary_embeddings[item] for item in temporal_test_ids]),
            validation_ids=temporal_validation_ids,
            validation_candidates=temporal_validation_candidates,
            validation_labels=temporal_validation_y,
            validation_headlines=headlines,
            validation_embeddings=np.asarray([
                primary_embeddings[item] for item in temporal_validation_ids
            ]),
            validation_gbm_scores=temporal_validation_gbm,
            evaluation_gbm_scores=temporal_test_gbm,
            tfidf_vectorizer=temporal_tfidf,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    )
    methods["temporal_holdout"] = temporal_results
    threshold_report["temporal_validation"] = temporal_thresholds

    return {
        "model_version": "phase5-clustering-v1",
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "methods": methods,
        "validation": {
            "group": group_validation_report["validation"],
            "temporal": temporal_validation_report["validation"],
        },
        "validation_thresholds": threshold_report,
        "tau_cluster": group_thresholds["lightgbm_average"],
        "n_group_test_headlines": len(group_test_ids),
        "n_temporal_holdout_headlines": len(temporal_test_ids),
        "n_group_test_candidates": len(group_test_candidates),
        "n_temporal_holdout_candidates": len(temporal_test_candidates),
    }
