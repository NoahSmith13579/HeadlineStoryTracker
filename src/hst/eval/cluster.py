"""Phase 5 cluster-level evaluation helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

from hst.cluster import cluster_headlines, pair_score
from hst.eval.metrics import bootstrap_clusters_by_story, cluster_metrics
from hst.models.clustering import _title_similarity

CLUSTER_METHODS = (
    "cosine_average",
    "tfidf_average",
    "near_exact_average",
    "hdbscan",
    "lightgbm_average",
    "lightgbm_single",
)


def evaluate_cluster_partition(
    y_true: Sequence[str],
    y_pred: Sequence[int | str],
    *,
    story_groups: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    result = cluster_metrics(y_true, y_pred)
    if story_groups is None:
        story_groups = list(y_true)
    bootstrap = bootstrap_clusters_by_story(
        y_true,
        y_pred,
        story_groups,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    result.update({
        f"{metric}_ci": bootstrap[f"{metric}_ci"]
        for metric in (
            "b_cubed_precision",
            "b_cubed_recall",
            "b_cubed_f1",
            "ari",
            "v_measure",
        )
    })
    result["n_stories"] = bootstrap["n_stories"]
    result["n_bootstrap_valid"] = bootstrap.get("n_bootstrap_valid", n_bootstrap)
    return result


def score_candidate_pairs(
    method: str,
    ids: Sequence[str],
    headlines: dict[str, dict[str, Any]],
    candidate_pairs: Sequence[dict[str, Any]],
    *,
    learned_probabilities: Sequence[float] | None = None,
    tfidf_vectorizer: TfidfVectorizer | None = None,
) -> list[dict[str, Any]]:
    """Score only the supplied candidate edges, preserving the common candidate set."""
    pairs = list(candidate_pairs)
    if not pairs:
        return []
    if method == "cosine_average":
        return [{**pair, "cosine": float(pair["cosine"])} for pair in pairs]
    if method == "lightgbm_average" or method == "lightgbm_single":
        if learned_probabilities is None or len(learned_probabilities) != len(pairs):
            raise ValueError("LightGBM probabilities must align with candidate pairs")
        return [
            {**pair, "probability": float(probability)}
            for pair, probability in zip(pairs, learned_probabilities, strict=True)
        ]
    if method == "tfidf_average":
        vectorizer = tfidf_vectorizer or TfidfVectorizer(lowercase=True).fit(
            [headlines[headline_id]["title_clean"] for headline_id in ids]
        )
        matrix = vectorizer.transform(
            [headlines[headline_id]["title_clean"] for headline_id in ids]
        )
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        left_indices = [positions[pair["a_id"]] for pair in pairs]
        right_indices = [positions[pair["b_id"]] for pair in pairs]
        similarities = np.asarray(
            matrix[left_indices].multiply(matrix[right_indices]).sum(axis=1)
        ).ravel()
        return [
            {
                **pair,
                "probability": float(np.clip(similarity, 0.0, 1.0)),
            }
            for pair, similarity in zip(pairs, similarities, strict=True)
        ]
    if method == "near_exact_average":
        return [
            {
                **pair,
                "probability": _title_similarity(
                    " ".join(headlines[pair["a_id"]]["title_clean"].casefold().split()),
                    " ".join(headlines[pair["b_id"]]["title_clean"].casefold().split()),
                ),
            }
            for pair in pairs
        ]
    raise ValueError(f"cannot score candidate pairs for method {method!r}")


def predict_cluster_labels(
    method: str,
    ids: Sequence[str],
    scored_pairs: Sequence[dict[str, Any]],
    tau: float,
    *,
    embeddings: np.ndarray | None = None,
) -> list[int]:
    if method == "hdbscan":
        if embeddings is None or len(embeddings) != len(ids):
            raise ValueError("HDBSCAN requires one embedding per headline")
        if len(ids) < 2:
            return [0] * len(ids)
        labels = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            metric="euclidean",
            copy=True,
        ).fit_predict(np.asarray(embeddings, dtype=np.float64))
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        candidate_edges = [
            {**pair, "probability": 1.0}
            for pair in scored_pairs
            if labels[positions[pair["a_id"]]] >= 0
            and labels[positions[pair["a_id"]]] == labels[positions[pair["b_id"]]]
        ]
        clusters = cluster_headlines(list(ids), candidate_edges, 0.0, method="single")
    else:
        linkage = "single" if method == "lightgbm_single" else "average"
        clusters = cluster_headlines(list(ids), list(scored_pairs), tau, method=linkage)
    positions = {headline_id: index for index, headline_id in enumerate(ids)}
    predictions = np.empty(len(ids), dtype=np.int64)
    for cluster_index, cluster in enumerate(clusters):
        for headline_id in cluster:
            predictions[positions[headline_id]] = cluster_index
    return predictions.tolist()


def tune_cluster_threshold(
    method: str,
    ids: Sequence[str],
    true_labels: Sequence[str],
    scored_pairs: Sequence[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    if method == "hdbscan":
        raise ValueError("HDBSCAN does not use a distance cut threshold")
    scores = [pair_score(pair) for pair in scored_pairs]
    candidates = sorted({0.0, 1.0, *(score for score in scores if 0.0 <= score <= 1.0)})
    best_threshold = candidates[0]
    best_result: dict[str, Any] | None = None
    for threshold in candidates:
        predictions = predict_cluster_labels(method, ids, scored_pairs, threshold)
        result = cluster_metrics(true_labels, predictions)
        if best_result is None or (
            result["b_cubed_f1"] > best_result["b_cubed_f1"]
            or (
                result["b_cubed_f1"] == best_result["b_cubed_f1"]
                and threshold < best_threshold
            )
        ):
            best_threshold = threshold
            best_result = result
    if best_result is None:
        raise ValueError("cluster threshold tuning produced no candidate")
    return best_threshold, best_result


def evaluate_cluster_partition_strata(
    ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[int | str],
    headlines: dict[str, dict[str, Any]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    if not (len(ids) == len(y_true) == len(y_pred)):
        raise ValueError("stratification inputs must align")
    strata: dict[str, list[int]] = {}
    date_counts = Counter(
        (headlines[headline_id].get("published_at")
         or headlines[headline_id]["first_seen_at"])[:10]
        for headline_id in ids
    )
    median_daily_volume = float(np.median(list(date_counts.values()))) if date_counts else 0.0
    day_groups: dict[str, list[int]] = {"quiet": [], "heavy": []}
    for index, headline_id in enumerate(ids):
        value = (
            headlines[headline_id].get("published_at")
            or headlines[headline_id]["first_seen_at"]
        )
        volume_class = "heavy" if date_counts[value[:10]] >= median_daily_volume else "quiet"
        day_groups[volume_class].append(index)
    strata.update({f"day_volume_{name}": values for name, values in day_groups.items()})

    gold_story_sizes = Counter(y_true)
    size_groups: dict[str, list[int]] = {
        "singleton": [],
        "2": [],
        "3_5": [],
        "6_plus": [],
    }
    for index, story_id in enumerate(y_true):
        size = gold_story_sizes[story_id]
        if size == 1:
            bucket = "singleton"
        elif size == 2:
            bucket = "2"
        elif size <= 5:
            bucket = "3_5"
        else:
            bucket = "6_plus"
        size_groups[bucket].append(index)
    strata.update({f"story_size_{name}": values for name, values in size_groups.items()})

    output = {"median_daily_volume": median_daily_volume, "groups": {}}
    for name, indices in strata.items():
        if not indices:
            continue
        subset_true = [y_true[index] for index in indices]
        output["groups"][name] = evaluate_cluster_partition(
            subset_true,
            [y_pred[index] for index in indices],
            story_groups=subset_true,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return output


def cluster_evaluation_report(
    methods: dict[str, tuple[list[str], list[int | str], list[str]]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, (y_true, y_pred, story_groups) in methods.items():
        report[name] = evaluate_cluster_partition(
            y_true,
            y_pred,
            story_groups=story_groups,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return report
