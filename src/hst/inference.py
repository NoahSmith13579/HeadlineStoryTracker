"""Production scoring guards and model loading helpers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def clamp_probability(value: Any) -> float:
    """Return a finite probability, clamping non-finite values to the nearest bound."""
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("probability must be numeric") from error
    if math.isnan(score):
        raise ValueError("probability must not be NaN")
    if math.isinf(score):
        return 1.0 if score > 0 else 0.0
    return float(np.clip(score, 0.0, 1.0))


def guard_candidate_pairs(
    pairs: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, Sequence[float]],
) -> list[dict[str, Any]]:
    """Drop pairs whose endpoint headline has no usable embedding."""
    guarded = []
    for pair in pairs:
        a_id = str(pair["a_id"])
        b_id = str(pair["b_id"])
        if a_id not in embeddings or b_id not in embeddings:
            continue
        if not np.isfinite(np.asarray(embeddings[a_id], dtype=np.float64)).all():
            continue
        if not np.isfinite(np.asarray(embeddings[b_id], dtype=np.float64)).all():
            continue
        guarded.append(dict(pair))
    return guarded


def assert_symmetric_probability_matrix(
    matrix: Sequence[Sequence[float]],
    *,
    atol: float = 1e-8,
) -> np.ndarray:
    """Validate and return a symmetric probability matrix."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("probability matrix must be square")
    if not np.isfinite(values).all():
        raise ValueError("probability matrix must contain only finite values")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("probability matrix values must be between zero and one")
    if not np.allclose(values, values.T, atol=atol, rtol=0.0):
        raise ValueError("probability matrix must be symmetric")
    return values.copy()


def compare_shadow_partitions(
    baseline_clusters: Sequence[Sequence[str]],
    learned_clusters: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compare two partitions on their shared headline universe."""
    headline_ids = sorted({
        headline_id
        for cluster in [*baseline_clusters, *learned_clusters]
        for headline_id in cluster
    })
    if not headline_ids:
        return {"ari": 1.0, "n_differing_stories": 0}
    baseline_by_id = {
        headline_id: cluster_index
        for cluster_index, cluster in enumerate(baseline_clusters)
        for headline_id in cluster
    }
    learned_by_id = {
        headline_id: cluster_index
        for cluster_index, cluster in enumerate(learned_clusters)
        for headline_id in cluster
    }
    baseline_labels = [baseline_by_id.get(headline_id, -1) for headline_id in headline_ids]
    learned_labels = [learned_by_id.get(headline_id, -1) for headline_id in headline_ids]
    from sklearn.metrics import adjusted_rand_score

    baseline_sets = [{headline_id for headline_id in cluster} for cluster in baseline_clusters]
    learned_sets = [{headline_id for headline_id in cluster} for cluster in learned_clusters]
    differing = sum(
        baseline_set not in learned_sets
        for baseline_set in baseline_sets
    ) + sum(
        learned_set not in baseline_sets
        for learned_set in learned_sets
    )
    return {
        "ari": float(adjusted_rand_score(baseline_labels, learned_labels)),
        "n_differing_stories": differing,
    }


def model_version(
    active_model: str,
    model_card_path: str | Path = "models/model_card.json",
) -> str:
    if active_model == "baseline":
        return "cosine-baseline"
    if active_model not in {"gbm", "stacked"}:
        raise ValueError("active_model must be baseline, gbm, or stacked")
    path = Path(model_card_path)
    if path.exists():
        card = json.loads(path.read_text(encoding="utf-8"))
        version = card.get("model_version")
        if isinstance(version, str) and version:
            if active_model == "stacked":
                return "phase6-lightgbm-stack-v1"
            return version
    return f"phase7-{active_model}-v1"


def load_gbm_candidate_scorer(
    ids: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    primary_embeddings: Mapping[str, Sequence[float]],
    *,
    gbm_path: str | Path = "models/gbm.txt",
    calibrator_path: str | Path = "models/calibrator.json",
    snapshot_path: str | Path = "eval/gold/headlines_snapshot.jsonl",
    pairs_path: str | Path = "eval/gold/pairs.jsonl",
    splits_path: str | Path = "eval/gold/splits.json",
    stories_path: str | Path = "eval/gold/stories.jsonl",
    secondary_embeddings: Mapping[str, Sequence[float]] | None = None,
    primary_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    secondary_model: str = "sentence-transformers/paraphrase-MiniLM-L3-v2",
    primary_cache: str | Path = "~/.cache/hst/phase4-primary.json",
    secondary_cache: str | Path = "~/.cache/hst/phase4-secondary.json",
):
    """Create a callable that scores live blocking candidates with the GBM."""
    import lightgbm as lgb

    from hst.embed import encode_titles
    from hst.features import FEATURE_NAMES, PairFeatureExtractor
    from hst.labeling.io import read_jsonl
    from hst.models.calibrate import load_calibrator
    from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(pairs_path, PairLabel)
    read_jsonl(stories_path, StoryLabel)
    gold = read_jsonl(snapshot_path, HeadlineRecord)
    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    train_pair_ids = set(splits["group"]["train_pair_ids"])
    pairs_by_id = {pair["pair_id"]: pair for pair in pairs}
    missing = train_pair_ids - set(pairs_by_id)
    if missing:
        raise ValueError(f"fixed split references missing pair IDs: {sorted(missing)[:5]}")
    train_pairs = [pairs_by_id[pair_id] for pair_id in sorted(train_pair_ids)]
    training_ids = {
        headline_id
        for pair in train_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }

    gold_by_id = {headline["id"]: headline for headline in gold}
    if any(headline_id not in gold_by_id for headline_id in training_ids):
        raise ValueError("training pairs reference headlines absent from the gold snapshot")
    live_by_id = {str(record["id"]): dict(record) for record in records}
    all_headlines = {**gold_by_id, **live_by_id}
    extractor = PairFeatureExtractor(training_ids, all_headlines, train_pairs)

    primary_by_id: dict[str, Sequence[float]] = dict(primary_embeddings)
    gold_primary = encode_titles(
        [headline["title_clean"] for headline in gold],
        primary_cache,
        model_name=primary_model,
    )
    for headline, vector in zip(gold, gold_primary, strict=True):
        primary_by_id[str(headline["id"])] = vector

    secondary_by_id: dict[str, Sequence[float]] = dict(secondary_embeddings or {})
    if str(secondary_cache) and not secondary_by_id:
        gold_secondary = encode_titles(
            [headline["title_clean"] for headline in gold],
            secondary_cache,
            model_name=secondary_model,
        )
        for headline, vector in zip(gold, gold_secondary, strict=True):
            secondary_by_id[str(headline["id"])] = vector
        live_secondary = encode_titles(
            [live_by_id[headline_id]["title_clean"] for headline_id in ids],
            secondary_cache,
            model_name=secondary_model,
        )
        for headline_id, vector in zip(ids, live_secondary, strict=True):
            secondary_by_id[str(headline_id)] = vector

    booster = lgb.Booster(model_file=str(gbm_path))
    calibrator = load_calibrator(calibrator_path)

    def score(candidate_pairs: Sequence[Mapping[str, Any]]) -> list[float]:
        guarded = guard_candidate_pairs(candidate_pairs, primary_by_id)
        guarded = guard_candidate_pairs(guarded, secondary_by_id)
        if not guarded:
            return []
        matrix = extractor.matrix(
            guarded,
            minilm_embeddings=primary_by_id,
            secondary_embeddings=secondary_by_id,
        )
        if matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError("GBM feature width does not match the model card")
        raw = np.asarray(booster.predict(matrix), dtype=np.float64)
        calibrated = calibrator.predict(raw)
        return [clamp_probability(value) for value in calibrated]

    return score
