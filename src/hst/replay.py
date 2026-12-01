"""Offline replay for stored headline history."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from hst.blocking import find_candidates
from hst.config import load_settings
from hst.embed import encode_titles
from hst.eval.cluster import predict_cluster_labels, score_candidate_pairs
from hst.features import FEATURE_NAMES, PairFeatureExtractor
from hst.labeling.io import read_jsonl
from hst.models.calibrate import load_calibrator
from hst.publish import read_headlines
from hst.schemas import HeadlineRecord, PairLabel, StoryLabel
from hst.tracking import track_clusters
from hst.window import headlines_in_window, parse_headline_time

METHOD_ALIASES = {
    "cosine": "cosine_average",
    "average": "cosine_average",
    "tfidf": "tfidf_average",
    "minhash": "near_exact_average",
    "near_exact": "near_exact_average",
    "lightgbm": "lightgbm_average",
    "single": "lightgbm_single",
}
METHODS = {
    "cosine_average",
    "tfidf_average",
    "near_exact_average",
    "hdbscan",
    "lightgbm_average",
    "lightgbm_single",
}


def _cached_candidate_features(
    pairs: list[dict[str, Any]],
    extractor: PairFeatureExtractor,
    feature_cache: dict[tuple[str, str], np.ndarray],
    primary_embeddings: dict[str, np.ndarray],
    secondary_embeddings: dict[str, np.ndarray],
) -> np.ndarray:
    missing: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in pairs:
        key = _candidate_pair_key(pair)
        if key not in feature_cache:
            missing.setdefault(key, pair)
    if missing:
        features = extractor.matrix(
            list(missing.values()),
            minilm_embeddings=primary_embeddings,
            secondary_embeddings=secondary_embeddings,
        )
        for key, feature in zip(missing, features, strict=True):
            feature_cache[key] = feature
    if not pairs:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([feature_cache[_candidate_pair_key(pair)] for pair in pairs])


def _candidate_pair_key(pair: dict[str, Any]) -> tuple[str, str]:
    a_id, b_id = str(pair["a_id"]), str(pair["b_id"])
    return (a_id, b_id) if a_id <= b_id else (b_id, a_id)


def _clusters_from_labels(ids: list[str], labels: list[int]) -> list[list[str]]:
    grouped: dict[int, list[str]] = {}
    for headline_id, label in zip(ids, labels, strict=True):
        grouped.setdefault(int(label), []).append(headline_id)
    return sorted(
        (sorted(cluster) for cluster in grouped.values()),
        key=lambda cluster: cluster[0],
    )


def replay(
    start: str,
    end: str,
    method: str,
    *,
    data_dir: str | Path = "data",
    output_dir: str | Path = "scratch/replay",
    settings_path: str | Path = "config/settings.yaml",
    cache_path: str | Path = "data/state/embedding_cache.json",
    secondary_cache_path: str | Path = "~/.cache/hst/phase4-secondary.json",
    pairs_path: str | Path = "eval/gold/pairs.jsonl",
    stories_path: str | Path = "eval/gold/stories.jsonl",
    snapshot_path: str | Path = "eval/gold/headlines_snapshot.jsonl",
    splits_path: str | Path = "eval/gold/splits.json",
    metrics_path: str | Path = "eval/gold/metrics.json",
    model_card_path: str | Path = "models/model_card.json",
    gbm_path: str | Path = "models/gbm.txt",
    calibrator_path: str | Path = "models/calibrator.json",
    primary_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    secondary_model: str = "sentence-transformers/paraphrase-MiniLM-L3-v2",
) -> dict[str, Any]:
    started_at = perf_counter()
    start_time = datetime.fromisoformat(start.replace("Z", "+00:00"))
    end_time = datetime.fromisoformat(end.replace("Z", "+00:00"))
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=UTC)
    if end_time.tzinfo is None:
        end_time = end_time.replace(tzinfo=UTC)
    start_time = start_time.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    end_time = end_time.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    if end_time < start_time:
        raise ValueError("replay end must not precede start")
    method = METHOD_ALIASES.get(method.lower(), method.lower())
    if method not in METHODS:
        raise ValueError(f"unknown replay method: {method}")

    settings = load_settings(settings_path)
    history_root = Path(data_dir)
    if not (history_root / "headlines").is_dir() and (
        history_root / "data" / "headlines"
    ).is_dir():
        history_root = history_root / "data"
    if not (history_root / "headlines").is_dir():
        raise FileNotFoundError(f"headline history directory not found under {data_dir}")
    records = read_headlines(history_root)
    if not records:
        raise ValueError(f"no stored headlines found under {history_root / 'headlines'}")
    english_records = [record for record in records if record["lang"] == "en"]
    record_by_id = {record["id"]: record for record in english_records}
    ids = list(record_by_id)
    primary_matrix = encode_titles(
        [record_by_id[headline_id]["title_clean"] for headline_id in ids],
        cache_path,
        model_name=primary_model,
    )
    primary_embeddings = dict(zip(ids, primary_matrix, strict=True))

    learned_scorer = None
    replay_tfidf_vectorizer = None
    tau = settings.get("tau_cluster")
    if method == "tfidf_average":
        pair_labels = read_jsonl(pairs_path, PairLabel)
        gold_headlines = read_jsonl(snapshot_path, HeadlineRecord)
        split_payload = json.loads(Path(splits_path).read_text(encoding="utf-8"))
        group_train_ids = set(split_payload["group"]["train_pair_ids"])
        pairs_by_id = {pair["pair_id"]: pair for pair in pair_labels}
        train_pairs = [pairs_by_id[pair_id] for pair_id in sorted(group_train_ids)]
        training_ids = {
            headline_id
            for pair in train_pairs
            for headline_id in (pair["a_id"], pair["b_id"])
        }
        gold_headlines_by_id = {headline["id"]: headline for headline in gold_headlines}
        replay_tfidf_vectorizer = TfidfVectorizer(lowercase=True).fit([
            gold_headlines_by_id[headline_id]["title_clean"]
            for headline_id in sorted(training_ids)
        ])
    if method in {"lightgbm_average", "lightgbm_single"}:
        pair_labels = read_jsonl(pairs_path, PairLabel)
        story_labels = read_jsonl(stories_path, StoryLabel)
        gold_headlines = read_jsonl(snapshot_path, HeadlineRecord)
        split_payload = json.loads(Path(splits_path).read_text(encoding="utf-8"))
        model_card = json.loads(Path(model_card_path).read_text(encoding="utf-8"))
        if model_card.get("feature_list") != FEATURE_NAMES:
            raise ValueError("model card feature list does not match the replay feature extractor")
        group_train_ids = set(split_payload["group"]["train_pair_ids"])
        pairs_by_id = {pair["pair_id"]: pair for pair in pair_labels}
        train_pairs = [pairs_by_id[pair_id] for pair_id in sorted(group_train_ids)]
        training_ids = {
            headline_id
            for pair in train_pairs
            for headline_id in (pair["a_id"], pair["b_id"])
        }
        gold_headlines_by_id = {headline["id"]: headline for headline in gold_headlines}
        story_by_headline = {
            headline_id: story["story_id"]
            for story in story_labels
            for headline_id in story["headline_ids"]
        }
        if any(headline_id not in gold_headlines_by_id for headline_id in training_ids):
            raise ValueError("training pairs reference headlines absent from the gold snapshot")
        all_headlines = {**gold_headlines_by_id, **record_by_id}
        extractor = PairFeatureExtractor(training_ids, all_headlines, train_pairs)
        primary_all = encode_titles(
            [row["title_clean"] for row in gold_headlines],
            cache_path,
            model_name=primary_model,
        )
        secondary_all = encode_titles(
            [row["title_clean"] for row in gold_headlines],
            secondary_cache_path,
            model_name=secondary_model,
        )
        primary_gold = {
            row["id"]: vector for row, vector in zip(gold_headlines, primary_all, strict=True)
        }
        secondary_gold = {
            row["id"]: vector for row, vector in zip(gold_headlines, secondary_all, strict=True)
        }
        for headline_id, vector in primary_embeddings.items():
            primary_gold[headline_id] = vector
        secondary_all_history = encode_titles(
            [record_by_id[headline_id]["title_clean"] for headline_id in ids],
            secondary_cache_path,
            model_name=secondary_model,
        )
        secondary_embeddings = dict(zip(ids, secondary_all_history, strict=True))
        primary_gold.update(primary_embeddings)
        secondary_gold.update(secondary_embeddings)

        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(gbm_path))
        calibrator = load_calibrator(calibrator_path)
        feature_cache: dict[tuple[str, str], np.ndarray] = {}

        def learned_scorer(candidate_pairs: list[dict[str, Any]]) -> list[float]:
            features = _cached_candidate_features(
                candidate_pairs,
                extractor,
                feature_cache,
                primary_gold,
                secondary_gold,
            )
            return calibrator.predict(booster.predict(features)).tolist()

        metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        thresholds = metrics["cluster_level"]["validation_thresholds"]["group_validation"]
        tau = thresholds["lightgbm_average"]

    if method in {"cosine_average", "tfidf_average", "near_exact_average"}:
        cluster_metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        thresholds = cluster_metrics["cluster_level"]["validation_thresholds"]["group_validation"]
        tau = thresholds[method]
    if method == "hdbscan":
        tau = 0.0
    if tau is None:
        raise ValueError("replay method has no persisted cluster threshold")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / "stories_state.json"
    hourly = []
    current = start_time
    while current <= end_time:
        window_records = headlines_in_window(records, settings["window_hours"], current)
        english = [record for record in window_records if record["lang"] == "en"]
        window_ids = [record["id"] for record in english]
        window_embeddings = np.asarray([
            primary_embeddings[headline_id] for headline_id in window_ids
        ])
        timestamps = [
            parse_headline_time(record)
            for record in english
        ]
        if any(timestamp is None for timestamp in timestamps):
            raise ValueError(f"replay window at {current.isoformat()} contains an invalid timestamp")
        timestamps = [timestamp for timestamp in timestamps if timestamp is not None]
        candidates = find_candidates(
            window_embeddings,
            timestamps,
            window_ids,
            k=settings["blocking_k"],
            window_hours=settings["window_hours"],
        ) if window_ids else []
        if method in {"lightgbm_average", "lightgbm_single"}:
            probabilities = learned_scorer(candidates) if candidates else []
            scored_candidates = score_candidate_pairs(
                method,
                window_ids,
                record_by_id,
                candidates,
                learned_probabilities=probabilities,
            )
        elif method == "hdbscan":
            scored_candidates = candidates
        else:
            scored_candidates = score_candidate_pairs(
                method,
                window_ids,
                record_by_id,
                candidates,
                tfidf_vectorizer=replay_tfidf_vectorizer,
            )
        labels = predict_cluster_labels(
            method,
            window_ids,
            scored_candidates,
            float(tau),
            embeddings=window_embeddings if method == "hdbscan" else None,
        ) if window_ids else []
        clusters = _clusters_from_labels(window_ids, labels)
        tracked, state = track_clusters(
            clusters,
            state_path,
            settings["id_match_min_jaccard"],
            death_hours=settings["story_death_hours"],
            now=current,
            first_seen_by_id={
                record["id"]: record["first_seen_at"]
                for record in english
            },
        )
        sizes = [len(cluster) for cluster in clusters]
        hourly.append({
            "timestamp": current.isoformat().replace("+00:00", "Z"),
            "n_headlines": len(window_ids),
            "n_candidates": len(candidates),
            "n_stories": len(clusters),
            "n_singletons": sum(size == 1 for size in sizes),
            "singleton_rate": sum(size == 1 for size in sizes) / len(clusters) if clusters else 0.0,
            "id_persistence": state["id_persistence"],
            "cluster_size_distribution": {
                str(size): sizes.count(size)
                for size in sorted(set(sizes))
            },
        })
        (destination / f"stories_{current.strftime('%Y%m%dT%H%MZ')}.json").write_text(
            json.dumps({
                "timestamp": current.isoformat(),
                "method": method,
                "clusters": clusters,
                "tracked": tracked,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        current += timedelta(hours=1)

    size_distribution: dict[str, int] = {}
    for row in hourly:
        for size, count in row["cluster_size_distribution"].items():
            size_distribution[size] = size_distribution.get(size, 0) + count
    summary = {
        "start": start_time.isoformat().replace("+00:00", "Z"),
        "end": end_time.isoformat().replace("+00:00", "Z"),
        "method": method,
        "tau_cluster": float(tau),
        "hourly": hourly,
        "runtime_seconds": perf_counter() - started_at,
        "mean_n_stories": (
            float(np.mean([row["n_stories"] for row in hourly]))
            if hourly else 0.0
        ),
        "id_persistence_mean": (
            float(np.mean([row["id_persistence"] for row in hourly]))
            if hourly else 0.0
        ),
        "aggregate_cluster_size_distribution": dict(
            sorted(size_distribution.items(), key=lambda item: int(item[0]))
        ),
        "singleton_rate_mean": (
            float(np.mean([row["singleton_rate"] for row in hourly]))
            if hourly else 0.0
        ),
    }
    (destination / "replay_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
