import json

import numpy as np

from hst.eval.cluster import (
    evaluate_cluster_partition,
    predict_cluster_labels,
    score_candidate_pairs,
    tune_cluster_threshold,
)
from hst.models.clustering import NearExactClusterMethod, TfidfClusterMethod
from hst.replay import _cached_candidate_features


def _headlines():
    return {
        "a": {
            "id": "a",
            "title_clean": "City council approves the new harbor plan",
            "published_at": "2026-11-20T12:00:00Z",
            "first_seen_at": "2026-11-20T12:00:00Z",
        },
        "b": {
            "id": "b",
            "title_clean": "City council approves a new harbor plan",
            "published_at": "2026-11-20T13:00:00Z",
            "first_seen_at": "2026-11-20T13:00:00Z",
        },
        "c": {
            "id": "c",
            "title_clean": "Local team wins championship final",
            "published_at": "2026-11-20T14:00:00Z",
            "first_seen_at": "2026-11-20T14:00:00Z",
        },
    }


def test_nonlearned_scorers_preserve_the_fixed_candidate_set():
    headlines = _headlines()
    candidates = [{"a_id": "a", "b_id": "b", "cosine": 0.8}]
    scores = score_candidate_pairs(
        "near_exact_average",
        ["a", "b", "c"],
        headlines,
        candidates,
    )
    assert len(scores) == 1
    assert (scores[0]["a_id"], scores[0]["b_id"]) == ("a", "b")
    assert 0 <= scores[0]["probability"] <= 1


def test_near_exact_and_tfidf_methods_only_connect_candidates():
    headlines = list(_headlines().values())
    ids = [row["id"] for row in headlines]
    candidates = [{"a_id": "a", "b_id": "b", "cosine": 0.8}]
    near_labels = NearExactClusterMethod(0.1, candidates).fit_predict(headlines)
    tfidf_labels = TfidfClusterMethod(0.1, candidates).fit_predict(headlines)
    assert near_labels[0] == near_labels[1]
    assert near_labels[2] != near_labels[0]
    assert tfidf_labels[0] == tfidf_labels[1]
    assert tfidf_labels[2] != tfidf_labels[0]


def test_phase5_threshold_tuning_and_cluster_intervals():
    ids = ["a", "b", "c"]
    labels = ["story-a", "story-a", "story-b"]
    pairs = [
        {"a_id": "a", "b_id": "b", "probability": 0.9},
        {"a_id": "b", "b_id": "c", "probability": 0.2},
    ]
    threshold, metrics = tune_cluster_threshold(
        "lightgbm_average",
        ids,
        labels,
        pairs,
    )
    prediction = predict_cluster_labels(
        "lightgbm_average",
        ids,
        pairs,
        threshold,
    )
    report = evaluate_cluster_partition(
        labels,
        prediction,
        n_bootstrap=30,
    )
    assert 0 <= threshold <= 1
    assert metrics["b_cubed_f1"] == 1
    assert report["b_cubed_f1"] == 1
    assert report["b_cubed_f1_ci"][0] <= report["b_cubed_f1_ci"][1]


def test_hdbscan_predictions_respect_candidate_connectivity():
    ids = ["a", "b", "c", "d"]
    embeddings = np.array([
        [1.0, 0.0],
        [0.99, 0.01],
        [-1.0, 0.0],
        [-0.99, 0.01],
    ])
    candidates = [
        {"a_id": "a", "b_id": "b", "cosine": 0.99},
        {"a_id": "c", "b_id": "d", "cosine": 0.99},
    ]
    labels = predict_cluster_labels(
        "hdbscan",
        ids,
        candidates,
        0.0,
        embeddings=embeddings,
    )
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_replay_reuses_feature_vectors_for_repeated_candidate_pairs():
    class Extractor:
        def __init__(self):
            self.calls = []

        def matrix(self, pairs, **_kwargs):
            self.calls.append(pairs)
            return np.array([[pair["value"]] for pair in pairs], dtype=float)

    extractor = Extractor()
    cache = {}
    first = [
        {"a_id": "a", "b_id": "b", "value": 1},
        {"a_id": "b", "b_id": "c", "value": 2},
    ]
    first_features = _cached_candidate_features(
        first,
        extractor,
        cache,
        {},
        {},
    )
    repeated_features = _cached_candidate_features(
        [
            {"a_id": "b", "b_id": "a", "value": 99},
            {"a_id": "c", "b_id": "b", "value": 99},
        ],
        extractor,
        cache,
        {},
        {},
    )
    assert first_features.tolist() == [[1.0], [2.0]]
    assert repeated_features.tolist() == first_features.tolist()
    assert len(extractor.calls) == 1


def test_replay_runs_the_selected_method_on_stored_headlines(tmp_path, monkeypatch):
    from hst.replay import replay

    data_dir = tmp_path / "data"
    headline_dir = data_dir / "headlines"
    headline_dir.mkdir(parents=True)
    records = [
        {
            "id": headline_id,
            "lang": "en",
            "title_clean": title,
            "source_id": "test",
            "published_at": "2026-11-20T00:00:00Z",
            "first_seen_at": "2026-11-20T00:00:00Z",
        }
        for headline_id, title in (
            ("a", "Council approves new harbor plan"),
            ("b", "Council approves the new harbor plan"),
            ("c", "Local team wins championship"),
        )
    ]
    (headline_dir / "2026-11-20.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        "seed: 1337\nwindow_hours: 72\nblocking_k: 15\n"
        "tau_baseline: 0.65\ntau_cluster: 0.6\n"
        "id_match_min_jaccard: 0.5\nstory_death_hours: 72\n",
        encoding="utf-8",
    )
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({
        "cluster_level": {
            "validation_thresholds": {
                "group_validation": {"cosine_average": 0.6},
            },
        },
    }), encoding="utf-8")
    vectors = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]])
    monkeypatch.setattr("hst.replay.encode_titles", lambda *_args, **_kwargs: vectors)

    summary = replay(
        "2026-11-20T00:00:00Z",
        "2026-11-20T00:00:00Z",
        "cosine",
        data_dir=data_dir,
        output_dir=tmp_path / "replay",
        settings_path=settings_path,
        metrics_path=metrics_path,
    )
    assert len(summary["hourly"]) == 1
    assert summary["hourly"][0]["n_headlines"] == 3
    output = json.loads(
        (tmp_path / "replay" / "stories_20261120T0000Z.json").read_text(encoding="utf-8")
    )
    assert output["method"] == "cosine_average"
    assert len(output["clusters"]) == 2
