"""Fit and evaluate the Phase 6 LightGBM stack."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hst.eval.cluster import (
    evaluate_cluster_partition,
    predict_cluster_labels,
    tune_cluster_threshold,
)
from hst.eval.metrics import (
    bootstrap_average_precision_difference_by_story,
    raw_ranking_report,
)
from hst.eval.pair import metric_report
from hst.models.baseline import tune_cosine_threshold
from hst.models.calibrate import fit_calibrator
from hst.models.cross_encoder import build_stacked_features
from hst.models.gbm import LightGBMPairModel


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


def _metric_set(
    labels: Sequence[int],
    scores: Sequence[float],
    pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    threshold: float,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    return metric_report(
        labels,
        scores,
        _story_groups(pairs, story_by_headline),
        threshold,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def evaluate_phase6_clusters(
    validation_ids: Sequence[str],
    validation_labels: Sequence[str],
    validation_candidates: Sequence[Mapping[str, Any]],
    validation_scores: Mapping[str, Sequence[float]],
    test_ids: Sequence[str],
    test_labels: Sequence[str],
    test_candidates: Sequence[Mapping[str, Any]],
    test_scores: Mapping[str, Sequence[float]],
    clean_test_ids: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Tune probability cuts on group validation and evaluate group-test clusters."""
    methods = (
        "cross_encoder_alone",
        "lightgbm_alone",
        "lightgbm_stacked",
    )
    if set(validation_scores) != set(methods) or set(test_scores) != set(methods):
        raise ValueError("cluster scores must include all three Phase 6 methods")
    if len(validation_ids) != len(validation_labels) or len(test_ids) != len(test_labels):
        raise ValueError("cluster IDs and gold story labels must align")
    if len(validation_ids) != len(set(validation_ids)) or len(test_ids) != len(set(test_ids)):
        raise ValueError("cluster headline IDs must be unique within each partition")
    if not set(clean_test_ids).issubset(test_ids):
        raise ValueError("clean test IDs must be a subset of group-test IDs")
    if not clean_test_ids:
        raise ValueError("clean group-test headline subset must not be empty")

    def score_candidates(
        candidates: Sequence[Mapping[str, Any]],
        scores: Sequence[float],
        allowed_ids: set[str],
    ) -> list[dict[str, Any]]:
        values = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(values) != len(candidates) or not np.isfinite(values).all():
            raise ValueError("candidate scores must align and be finite")
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError("candidate scores must be probabilities")
        result = []
        for pair, probability in zip(candidates, values, strict=True):
            if pair["a_id"] not in allowed_ids or pair["b_id"] not in allowed_ids:
                raise ValueError("candidate edge escapes its headline partition")
            result.append({
                "a_id": pair["a_id"],
                "b_id": pair["b_id"],
                "probability": float(probability),
            })
        return result

    validation_id_set = set(validation_ids)
    test_id_set = set(test_ids)
    clean_id_set = set(clean_test_ids)
    group_test = {}
    clean_subset = {}
    validation_thresholds = {}
    for method in methods:
        validation_edges = score_candidates(
            validation_candidates,
            validation_scores[method],
            validation_id_set,
        )
        test_edges = score_candidates(
            test_candidates,
            test_scores[method],
            test_id_set,
        )
        threshold, validation_metrics = tune_cluster_threshold(
            "lightgbm_average",
            validation_ids,
            validation_labels,
            validation_edges,
        )
        test_predictions = predict_cluster_labels(
            "lightgbm_average",
            test_ids,
            test_edges,
            threshold,
        )
        group_test[method] = evaluate_cluster_partition(
            test_labels,
            test_predictions,
            story_groups=test_labels,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

        clean_positions = [
            index for index, headline_id in enumerate(test_ids)
            if headline_id in clean_id_set
        ]
        clean_labels = [test_labels[index] for index in clean_positions]
        clean_ids = [test_ids[index] for index in clean_positions]
        clean_predictions = predict_cluster_labels(
            "lightgbm_average",
            clean_ids,
            [
                edge for edge in test_edges
                if edge["a_id"] in clean_id_set and edge["b_id"] in clean_id_set
            ],
            threshold,
        )
        clean_subset[method] = evaluate_cluster_partition(
            clean_labels,
            clean_predictions,
            story_groups=clean_labels,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        validation_thresholds[method] = {
            "threshold": threshold,
            "validation_metrics": validation_metrics,
        }

    return {
        "model_version": "phase6-lightgbm-stack-v1",
        "n_bootstrap": n_bootstrap,
        "n_validation_headlines": len(validation_ids),
        "n_group_test_headlines": len(test_ids),
        "n_clean_group_test_headlines": len(clean_test_ids),
        "n_validation_candidates": len(validation_candidates),
        "n_group_test_candidates": len(test_candidates),
        "validation_thresholds": validation_thresholds,
        "group_test": group_test,
        "clean_subset": clean_subset,
    }


def fit_and_evaluate_phase6_stack(
    train_features: np.ndarray,
    validation_features: np.ndarray,
    test_features: np.ndarray,
    train_oof_scores: Sequence[float],
    validation_cross_encoder_scores: Sequence[float],
    test_cross_encoder_scores: Sequence[float],
    train_pairs: Sequence[Mapping[str, Any]],
    validation_pairs: Sequence[Mapping[str, Any]],
    test_pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    parameters: Mapping[str, Any],
    *,
    clean_test_indices: Sequence[int],
    test_cosine_scores: Sequence[float] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Train baseline and stacked GBMs, calibrate on validation, evaluate held-out test."""
    matrices = [
        np.asarray(train_features, dtype=np.float64),
        np.asarray(validation_features, dtype=np.float64),
        np.asarray(test_features, dtype=np.float64),
    ]
    train_x, validation_x, test_x = matrices
    cross_scores = [
        np.asarray(values, dtype=np.float64).reshape(-1)
        for values in (
            train_oof_scores,
            validation_cross_encoder_scores,
            test_cross_encoder_scores,
        )
    ]
    train_ce, validation_ce, test_ce = cross_scores
    if any(matrix.ndim != 2 for matrix in matrices):
        raise ValueError("engineered feature matrices must be two-dimensional")
    if not train_x.shape[1] or any(matrix.shape[1] != train_x.shape[1] for matrix in matrices):
        raise ValueError("engineered feature matrices must have matching nonzero widths")
    for matrix, pairs in zip(
        matrices,
        (train_pairs, validation_pairs, test_pairs),
        strict=True,
    ):
        if matrix.shape[0] != len(pairs) or not np.isfinite(matrix).all():
            raise ValueError("feature matrix rows must match pairs and be finite")
    for scores, pairs in zip(
        cross_scores,
        (train_pairs, validation_pairs, test_pairs),
        strict=True,
    ):
        if len(scores) != len(pairs) or not np.isfinite(scores).all():
            raise ValueError("cross-encoder scores must match pairs and be finite")
        if np.any((scores < 0.0) | (scores > 1.0)):
            raise ValueError("cross-encoder scores must be probabilities")
    if not clean_test_indices:
        raise ValueError("clean group-test subset must not be empty")
    if any(index < 0 or index >= len(test_pairs) for index in clean_test_indices):
        raise ValueError("clean test subset contains an invalid pair index")

    y_train = [int(pair["label"]) for pair in train_pairs]
    y_validation = [int(pair["label"]) for pair in validation_pairs]
    y_test = [int(pair["label"]) for pair in test_pairs]
    if len(set(y_train)) != 2 or len(set(y_validation)) != 2 or len(set(y_test)) != 2:
        raise ValueError("train, validation, and group-test data must contain both labels")

    model_parameters = dict(parameters)
    model_parameters.setdefault("n_jobs", 1)
    base_model = LightGBMPairModel(model_parameters).fit(train_x, y_train)
    stacked_model = LightGBMPairModel(model_parameters).fit(
        build_stacked_features(train_x, train_ce),
        y_train,
    )

    validation_base_raw = base_model.predict_proba(validation_x)
    test_base_raw = base_model.predict_proba(test_x)
    validation_stack_raw = stacked_model.predict_proba(
        build_stacked_features(validation_x, validation_ce)
    )
    test_stack_raw = stacked_model.predict_proba(
        build_stacked_features(test_x, test_ce)
    )

    cross_encoder_calibrator = fit_calibrator(y_validation, validation_ce)
    base_calibrator = fit_calibrator(y_validation, validation_base_raw)
    stack_calibrator = fit_calibrator(y_validation, validation_stack_raw)
    validation_cross_calibrated = cross_encoder_calibrator.predict(validation_ce)
    test_cross_calibrated = cross_encoder_calibrator.predict(test_ce)
    validation_base_calibrated = base_calibrator.predict(validation_base_raw)
    test_base_calibrated = base_calibrator.predict(test_base_raw)
    validation_stack_calibrated = stack_calibrator.predict(validation_stack_raw)
    test_stack_calibrated = stack_calibrator.predict(test_stack_raw)

    thresholds = {
        "cross_encoder_alone": tune_cosine_threshold(
            y_validation,
            validation_cross_calibrated,
        )[0],
        "lightgbm_alone": tune_cosine_threshold(
            y_validation,
            validation_base_calibrated,
        )[0],
        "lightgbm_stacked": tune_cosine_threshold(
            y_validation,
            validation_stack_calibrated,
        )[0],
    }
    test_scores = {
        "cross_encoder_alone": test_cross_calibrated,
        "lightgbm_alone": test_base_calibrated,
        "lightgbm_stacked": test_stack_calibrated,
    }
    group_test = {
        name: _metric_set(
            y_test,
            scores,
            test_pairs,
            story_by_headline,
            thresholds[name],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for name, scores in test_scores.items()
    }

    clean_indices = list(clean_test_indices)
    clean_pairs = [test_pairs[index] for index in clean_indices]
    clean_labels = [y_test[index] for index in clean_indices]
    clean_subset = {
        "n": len(clean_indices),
        "methods": {
            name: _metric_set(
                clean_labels,
                [float(scores[index]) for index in clean_indices],
                clean_pairs,
                story_by_headline,
                thresholds[name],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            for name, scores in test_scores.items()
        },
    }
    differences = {
        "stack_vs_lightgbm_alone": bootstrap_average_precision_difference_by_story(
            y_test,
            test_base_calibrated,
            test_stack_calibrated,
            _story_groups(test_pairs, story_by_headline),
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "stack_vs_cross_encoder": bootstrap_average_precision_difference_by_story(
            y_test,
            test_cross_calibrated,
            test_stack_calibrated,
            _story_groups(test_pairs, story_by_headline),
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
    raw_ranking = (
        raw_ranking_report(
            y_test,
            {
                "cross_encoder_alone": test_ce,
                "lightgbm_alone": test_base_raw,
                "lightgbm_stacked": test_stack_raw,
            },
            test_cosine_scores,
            _story_groups(test_pairs, story_by_headline),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        if test_cosine_scores is not None
        else None
    )
    return {
        "report": {
            "raw_ranking": raw_ranking,
            "model_version": "phase6-lightgbm-stack-v1",
            "n_train_pairs": len(train_pairs),
            "n_validation_pairs": len(validation_pairs),
            "n_group_test_pairs": len(test_pairs),
            "validation_thresholds": thresholds,
            "group_test": group_test,
            "clean_subset": clean_subset,
            "story_bootstrap_average_precision_differences": differences,
            "calibration": {
                "cross_encoder_alone": {
                    "validation": {
                        "thresholds": cross_encoder_calibrator.thresholds,
                        "probabilities": cross_encoder_calibrator.probabilities,
                    },
                },
                "lightgbm_alone": {
                    "validation": {
                        "thresholds": base_calibrator.thresholds,
                        "probabilities": base_calibrator.probabilities,
                    },
                },
                "lightgbm_stacked": {
                    "validation": {
                        "thresholds": stack_calibrator.thresholds,
                        "probabilities": stack_calibrator.probabilities,
                    },
                },
            },
            "n_oof_train_pairs": len(train_oof_scores),
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        },
        "base_model": base_model,
        "stacked_model": stacked_model,
        "base_calibrator": base_calibrator,
        "stacked_calibrator": stack_calibrator,
        "cross_encoder_calibrator": cross_encoder_calibrator,
        "validation_scores": {
            "cross_encoder_alone": validation_cross_calibrated.tolist(),
            "lightgbm_alone": validation_base_calibrated.tolist(),
            "lightgbm_stacked": validation_stack_calibrated.tolist(),
        },
        "test_scores": {
            name: np.asarray(scores, dtype=np.float64).tolist()
            for name, scores in test_scores.items()
        },
    }
