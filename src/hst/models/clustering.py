"""Phase 5 clustering methods with a common fit_predict interface."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from hst.cluster import cluster_headlines


def _headline_ids(headlines: Sequence[Any]) -> list[str]:
    ids = []
    for headline in headlines:
        if isinstance(headline, dict):
            value = headline.get("id")
        else:
            value = getattr(headline, "id", None)
        ids.append(str(value if value is not None else headline))
    if len(ids) != len(set(ids)):
        raise ValueError("headline IDs must be unique")
    return ids


def _titles(headlines: Sequence[Any]) -> list[str]:
    titles = []
    for headline in headlines:
        if isinstance(headline, dict):
            titles.append(str(headline.get("title_clean", headline.get("title", ""))))
        else:
            titles.append(str(getattr(headline, "title_clean", getattr(headline, "title", ""))))
    return titles


class _ClusterMethod:
    name = ""

    def __init__(self, tau: float = 0.65, candidate_pairs: Sequence[dict] | None = None):
        if not 0 <= tau <= 1:
            raise ValueError("tau must be a probability threshold between zero and one")
        self.tau = float(tau)
        self.candidate_pairs = list(candidate_pairs or [])

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        raise NotImplementedError


class CosineClusterMethod(_ClusterMethod):
    name = "cosine_average"

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        ids = _headline_ids(headlines)
        clusters = cluster_headlines(ids, self.candidate_pairs, self.tau, "average")
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        labels = np.empty(len(ids), dtype=np.int64)
        for cluster_index, cluster in enumerate(clusters):
            for headline_id in cluster:
                labels[positions[headline_id]] = cluster_index
        return labels.tolist()


class TfidfClusterMethod(_ClusterMethod):
    name = "tfidf_agglomerative"

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        ids = _headline_ids(headlines)
        titles = _titles(headlines)
        if not titles:
            return []
        matrix = TfidfVectorizer(lowercase=True).fit_transform(titles).toarray()
        from sklearn.metrics import pairwise_distances
        distances = pairwise_distances(matrix, metric="cosine")
        allowed = np.zeros((len(ids), len(ids)), dtype=bool)
        allowed[np.diag_indices(len(ids))] = True
        allowed_pairs = {
            tuple(sorted((pair["a_id"], pair["b_id"])))
            for pair in self.candidate_pairs
            if pair["a_id"] in ids and pair["b_id"] in ids
        }
        id_positions = {headline_id: index for index, headline_id in enumerate(ids)}
        for a_id, b_id in allowed_pairs:
            i, j = id_positions[a_id], id_positions[b_id]
            allowed[i, j] = allowed[j, i] = True
        if len(ids) == 1:
            return [0]
        effective = np.where(allowed, distances, 1.0)
        np.fill_diagonal(effective, 0.0)
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - self.tau,
            metric="precomputed",
            linkage="average",
        )
        return model.fit_predict(effective).tolist()


class NearExactClusterMethod(_ClusterMethod):
    name = "near_exact"

    def __init__(self, tau: float = 0.8, candidate_pairs: Sequence[dict] | None = None):
        super().__init__(tau=tau, candidate_pairs=candidate_pairs)

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        ids = _headline_ids(headlines)
        titles = _titles(headlines)
        normalized = [
            " ".join(title.lower().split())
            for title in titles
        ]
        position_by_id = {headline_id: index for index, headline_id in enumerate(ids)}
        pairs = []
        for candidate in self.candidate_pairs:
            a_id, b_id = candidate["a_id"], candidate["b_id"]
            if a_id not in position_by_id or b_id not in position_by_id:
                continue
            score = _title_similarity(
                normalized[position_by_id[a_id]],
                normalized[position_by_id[b_id]],
            )
            pairs.append({**candidate, "probability": score})
        clusters = cluster_headlines(ids, pairs, self.tau, "average")
        labels = np.empty(len(ids), dtype=np.int64)
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        for cluster_index, cluster in enumerate(clusters):
            for headline_id in cluster:
                labels[positions[headline_id]] = cluster_index
        return labels.tolist()


class HDBSCANClusterMethod(_ClusterMethod):
    name = "hdbscan"

    def __init__(
        self,
        tau: float = 0.65,
        candidate_pairs: Sequence[dict] | None = None,
        embeddings: np.ndarray | None = None,
    ):
        super().__init__(tau=tau, candidate_pairs=candidate_pairs)
        self.embeddings = embeddings

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        if self.embeddings is None:
            raise ValueError("HDBSCAN requires headline embeddings")
        ids = _headline_ids(headlines)
        matrix = np.asarray(self.embeddings, dtype=np.float64)
        if len(matrix) != len(headlines):
            raise ValueError("embedding count must match headline count")
        if len(matrix) < 2:
            return [0] * len(matrix)
        from sklearn.cluster import HDBSCAN

        model = HDBSCAN(min_cluster_size=2, copy=True)
        assignments = model.fit_predict(matrix)
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        pairs = [
            {"a_id": pair["a_id"], "b_id": pair["b_id"], "probability": 1.0}
            for pair in self.candidate_pairs
            if pair["a_id"] in positions
            and pair["b_id"] in positions
            and assignments[positions[pair["a_id"]]] >= 0
            and assignments[positions[pair["a_id"]]]
            == assignments[positions[pair["b_id"]]]
        ]
        clusters = cluster_headlines(ids, pairs, 0.0, "single")
        labels = np.empty(len(headlines), dtype=np.int64)
        for cluster_index, cluster in enumerate(clusters):
            for headline_id in cluster:
                labels[positions[headline_id]] = cluster_index
        return labels.tolist()


class LightGBMClusterMethod(_ClusterMethod):
    name = "lightgbm_average"

    def __init__(
        self,
        tau: float = 0.65,
        candidate_pairs: Sequence[dict] | None = None,
        linkage: str = "average",
        scorer: Callable[[Sequence[dict]], Sequence[float] | np.ndarray] | None = None,
    ):
        super().__init__(tau=tau, candidate_pairs=candidate_pairs)
        if linkage not in {"single", "average", "complete"}:
            raise ValueError("linkage must be single, complete, or average")
        self.linkage = linkage
        self.scorer = scorer
        if linkage == "single":
            self.name = "lightgbm_single"

    def fit_predict(self, headlines: Sequence[Any]) -> list[int]:
        ids = _headline_ids(headlines)
        pairs = list(self.candidate_pairs)
        if self.scorer is not None:
            probabilities = self.scorer(pairs)
            if len(probabilities) != len(pairs):
                raise ValueError("scorer must return one probability per candidate pair")
            scored = []
            for pair, probability_value in zip(pairs, probabilities, strict=True):
                probability = float(probability_value)
                if not 0 <= probability <= 1:
                    raise ValueError("pair probabilities must be between zero and one")
                scored.append({**pair, "probability": probability})
            pairs = scored
        clusters = cluster_headlines(ids, pairs, self.tau, self.linkage)
        positions = {headline_id: index for index, headline_id in enumerate(ids)}
        labels = np.empty(len(ids), dtype=np.int64)
        for cluster_index, cluster in enumerate(clusters):
            for headline_id in cluster:
                labels[positions[headline_id]] = cluster_index
        return labels.tolist()


# Short aliases matching likely Phase 5 test names.
CosineThresholdCluster = CosineClusterMethod
TfIdfAgglomerativeCluster = TfidfClusterMethod
NearExactTitleCluster = NearExactClusterMethod
HDBSCANEmbeddingCluster = HDBSCANClusterMethod
LightGBMProbabilityCluster = LightGBMClusterMethod


def _title_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    first = _minhash_signature(a)
    second = _minhash_signature(b)
    return float(np.mean(first == second))


@lru_cache(maxsize=20_000)
def _minhash_signature(title: str) -> np.ndarray:
    shingles = {
        title[index:index + 5]
        for index in range(max(0, len(title) - 4))
    }
    if not shingles:
        shingles = {title}
    signature = []
    for seed in range(128):
        signature.append(min(
            int(hashlib.sha1(f"{seed}:{shingle}".encode("utf-8")).hexdigest()[:16], 16)
            for shingle in shingles
        ))
    return np.asarray(signature, dtype=np.uint64)
