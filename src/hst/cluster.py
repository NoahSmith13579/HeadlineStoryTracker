"""Sparse baseline clustering for Phase 2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def pair_score(pair: dict) -> float:
    """Read a candidate score from probability and legacy cosine pair schemas."""
    for key in ("probability", "score", "cosine"):
        if key in pair:
            score = float(pair[key])
            if not math.isfinite(score):
                raise ValueError(
                    f"candidate pair {pair.get('a_id')}::{pair.get('b_id')} score must be finite"
                )
            if key != "cosine" and not 0 <= score <= 1:
                raise ValueError(
                    f"{key} score for {pair.get('a_id')}::{pair.get('b_id')} "
                    f"must be a probability between zero and one: {score}"
                )
            if key == "cosine" and not -1.0 <= score <= 1.000001:
                raise ValueError("cosine scores must be between -1 and 1")
            return float(np.clip(score, -1.0, 1.0))
    raise KeyError("candidate pair has no probability, score, or cosine field")


def connected_components(ids: list[str], candidate_pairs: list[dict]) -> list[list[str]]:
    graph = {story_id: set() for story_id in ids}
    for pair in candidate_pairs:
        a_id = pair["a_id"]
        b_id = pair["b_id"]
        if a_id not in graph or b_id not in graph:
            continue
        graph[a_id].add(b_id)
        graph[b_id].add(a_id)
    components: list[list[str]] = []
    unseen = set(ids)
    for start in ids:
        if start not in unseen:
            continue
        stack = [start]
        unseen.remove(start)
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in sorted(graph[node]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return components


def cluster_headlines(
    ids: list[str],
    candidate_pairs: list[dict],
    tau: float,
    method: str = "average",
) -> list[list[str]]:
    if not 0 <= tau <= 1:
        raise ValueError("tau must be a probability threshold between zero and one")
    if method not in {"single", "complete", "average"}:
        raise ValueError("method must be one of single, complete, or average")
    candidate_scores = {
        tuple(sorted((pair["a_id"], pair["b_id"]))): pair_score(pair)
        for pair in candidate_pairs
    }
    labels: list[list[str]] = []
    for component in connected_components(ids, candidate_pairs):
        if len(component) == 1:
            labels.append(component)
            continue
        distance = np.ones((len(component), len(component)), dtype=np.float64)
        positions = {story_id: i for i, story_id in enumerate(component)}
        np.fill_diagonal(distance, 0.0)
        for (a_id, b_id), score in candidate_scores.items():
            if a_id in positions and b_id in positions:
                pair_distance = float(np.clip(1.0 - score, 0.0, 2.0))
                distance[positions[a_id], positions[b_id]] = pair_distance
                distance[positions[b_id], positions[a_id]] = pair_distance
        if np.max(distance) <= 0:
            labels.append(component)
            continue
        tree = linkage(squareform(distance, checks=False), method=method)
        assignments = fcluster(tree, t=1.0 - tau, criterion="distance")
        groups: dict[int, list[str]] = {}
        for story_id, assignment in zip(component, assignments, strict=True):
            groups.setdefault(int(assignment), []).append(story_id)
        labels.extend(sorted((sorted(group) for group in groups.values()), key=lambda x: x[0]))
    return sorted(labels, key=lambda group: group[0])


def tune_tau_cluster(
    ids: list[str],
    candidate_pairs: list[dict],
    story_by_headline: dict[str, str],
    *,
    candidates: list[float] | None = None,
    method: str = "average",
) -> tuple[float, dict[str, float | int]]:
    """Tune a probability cut on validation stories using B-cubed F1."""
    from hst.eval.metrics import cluster_metrics

    if method not in {"single", "complete", "average"}:
        raise ValueError("method must be one of single, complete, or average")
    if not ids:
        raise ValueError("tau tuning requires headline IDs")
    missing = [headline_id for headline_id in ids if headline_id not in story_by_headline]
    if missing:
        raise ValueError(f"headline IDs missing story labels: {missing[:5]}")
    scores = [pair_score(pair) for pair in candidate_pairs]
    threshold_values = (
        [score for score in scores if 0.0 <= score <= 1.0]
        if candidates is None
        else [float(value) for value in candidates]
    )
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in threshold_values):
        raise ValueError("threshold candidates must be finite probabilities between zero and one")
    thresholds = sorted(set([0.0, 1.0, *threshold_values]))
    y_true = [story_by_headline[headline_id] for headline_id in ids]
    best_threshold = thresholds[0]
    best = {"b_cubed_f1": -1.0}
    for threshold in thresholds:
        clusters = cluster_headlines(ids, candidate_pairs, threshold, method=method)
        y_pred = [0] * len(ids)
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        for cluster_index, cluster in enumerate(clusters):
            for headline_id in cluster:
                y_pred[positions[headline_id]] = cluster_index
        result = cluster_metrics(y_true, y_pred)
        if (
            float(result["b_cubed_f1"]) > float(best["b_cubed_f1"])
            or (
                float(result["b_cubed_f1"]) == float(best["b_cubed_f1"])
                and threshold < best_threshold
            )
        ):
            best_threshold = float(threshold)
            best = result
    return best_threshold, best


def find_chaining_cases(
    ids: list[str],
    candidate_pairs: list[dict],
    tau: float,
    true_labels: dict[str, str] | None = None,
    *,
    headlines: dict[str, dict] | None = None,
    limit: int = 5,
) -> list[dict]:
    """Return concrete cases where single linkage is more merged than average linkage."""
    if limit < 1:
        raise ValueError("limit must be positive")
    average = cluster_headlines(ids, candidate_pairs, tau, method="average")
    single = cluster_headlines(ids, candidate_pairs, tau, method="single")
    average_sets = [{headline_id for headline_id in cluster} for cluster in average]
    single_sets = [{headline_id for headline_id in cluster} for cluster in single]
    cases = []
    for cluster in single_sets:
        if cluster in average_sets:
            continue
        split_parts = [
            sorted(part)
            for part in average_sets
            if part and part <= cluster
        ]
        if len(split_parts) < 2:
            continue
        if true_labels is not None:
            known_labels = {
                true_labels[headline_id]
                for headline_id in cluster
                if headline_id in true_labels
            }
            if len(known_labels) < 2:
                continue
            if any(
                len({
                    true_labels[headline_id]
                    for headline_id in part
                    if headline_id in true_labels
                }) > 1
                for part in split_parts
            ):
                continue
        case_pairs = [
            pair for pair in candidate_pairs
            if pair["a_id"] in cluster and pair["b_id"] in cluster
        ]
        case = {
            "headline_ids": sorted(cluster),
            "single_linkage": sorted(cluster),
            "average_linkage": split_parts,
            "candidate_pairs": case_pairs,
        }
        if true_labels is not None:
            case["story_labels"] = {
                headline_id: true_labels[headline_id]
                for headline_id in sorted(cluster)
                if headline_id in true_labels
            }
        if headlines is not None:
            case["headlines"] = [
                {
                    "id": headline_id,
                    "title": headlines[headline_id]["title_clean"],
                    "source_id": headlines[headline_id]["source_id"],
                    "published_at": headlines[headline_id].get("published_at"),
                }
                for headline_id in sorted(cluster)
                if headline_id in headlines
            ]
        cases.append(case)
        if len(cases) >= limit:
            break
    return cases


def export_chaining_cases(
    ids: list[str],
    candidate_pairs: list[dict],
    tau: float,
    path: str | Path,
    true_labels: dict[str, str] | None = None,
    *,
    headlines: dict[str, dict] | None = None,
    limit: int = 5,
) -> list[dict]:
    cases = find_chaining_cases(
        ids,
        candidate_pairs,
        tau,
        true_labels,
        headlines=headlines,
        limit=limit,
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return cases
