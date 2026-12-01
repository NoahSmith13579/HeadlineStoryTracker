import json
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from hst.inference import (
    assert_symmetric_probability_matrix,
    clamp_probability,
    compare_shadow_partitions,
    guard_candidate_pairs,
)


def test_probability_guards_clamp_and_drop_missing_embeddings():
    assert clamp_probability(1.4) == 1.0
    assert clamp_probability(-0.2) == 0.0
    with pytest.raises(ValueError, match="numeric"):
        clamp_probability("unknown")
    pairs = [
        {"a_id": "a", "b_id": "b"},
        {"a_id": "a", "b_id": "missing"},
    ]
    assert guard_candidate_pairs(pairs, {"a": [1.0], "b": [1.0]}) == [pairs[0]]


def test_probability_matrix_must_be_symmetric():
    matrix = assert_symmetric_probability_matrix([[1.0, 0.2], [0.2, 1.0]])
    np.testing.assert_array_equal(matrix, np.array([[1.0, 0.2], [0.2, 1.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        assert_symmetric_probability_matrix([[1.0, 0.2], [0.1, 1.0]])


def test_shadow_partition_comparison_is_deterministic():
    comparison = compare_shadow_partitions(
        [["a", "b"], ["c"]],
        [["a"], ["b", "c"]],
    )
    assert comparison["ari"] == -0.5
    assert comparison["n_differing_stories"] == 4


def test_golden_cluster_file_matches_fixed_result():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "golden_clusters.json").read_text(
            encoding="utf-8"
        )
    )
    from hst.cluster import cluster_headlines

    assert cluster_headlines(
        fixture["ids"],
        fixture["pairs"],
        fixture["tau"],
    ) == fixture["clusters"]


def test_missing_gbm_triggers_fallback_and_still_publishes(tmp_path):
    from hst.__main__ import run_cluster_command, run_publish_command
    from hst.health import write_health

    data_dir = tmp_path / "data"
    headline_dir = data_dir / "headlines"
    headline_dir.mkdir(parents=True)
    state_dir = data_dir / "state"
    state_dir.mkdir()
    now = datetime.now(UTC)
    record = {
        "id": "0123456789abcdef",
        "source_id": "wire",
        "title_raw": "A verified event",
        "title_clean": "A verified event",
        "url": "https://example.com/event",
        "url_canonical": "https://example.com/event",
        "published_at": now.isoformat().replace("+00:00", "Z"),
        "published_at_source": "feed",
        "first_seen_at": now.isoformat().replace("+00:00", "Z"),
        "lang": "en",
        "dup_of": None,
    }
    (headline_dir / f"{now.date().isoformat()}.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )
    write_health(
        state_dir / "health.json",
        generated_at=now.isoformat().replace("+00:00", "Z"),
        duration_s=1.0,
        n_new_headlines=1,
        feeds=[],
        quality={
            "null_timestamp_rate": 0.0,
            "dup_rate": 0.0,
            "non_english_rate": 0.0,
        },
        clustering={
            "n_clusters": 1,
            "median_size": 1.0,
            "singleton_rate": 1.0,
            "id_persistence": 1.0,
        },
    )

    settings = tmp_path / "settings.yaml"
    settings.write_text(
        "\n".join([
            "seed: 1337",
            "window_hours: 72",
            "blocking_k: 15",
            "tau_baseline: 0.65",
            "tau_cluster: 0.5",
            "id_match_min_jaccard: 0.5",
            "story_death_hours: 72",
            "scoring_fallback_minutes: 8",
            "active_model: gbm",
        ]),
        encoding="utf-8",
    )
    embeddings = tmp_path / "embeddings.npy"
    np.save(embeddings, np.array([[1.0, 0.0]], dtype=np.float32))
    (tmp_path / "embeddings.npy.ids.json").write_text(
        json.dumps([record["id"]]),
        encoding="utf-8",
    )
    cluster_output = tmp_path / "clusters.json"
    args = Namespace(
        data_dir=str(data_dir),
        embeddings=str(embeddings),
        state=str(state_dir / "stories_state.json"),
        settings=str(settings),
        output=str(cluster_output),
        method="average",
        gbm=str(tmp_path / "missing-gbm.txt"),
        calibrator=str(tmp_path / "missing-calibrator.json"),
        model_card=str(tmp_path / "missing-model-card.json"),
        snapshot=str(tmp_path / "missing-snapshot.jsonl"),
        pairs=str(tmp_path / "missing-pairs.jsonl"),
        splits=str(tmp_path / "missing-splits.json"),
        stories=str(tmp_path / "missing-stories.jsonl"),
        cache=str(tmp_path / "primary.json"),
        secondary_cache=str(tmp_path / "secondary.json"),
    )
    assert run_cluster_command(args) == 0

    result = json.loads(cluster_output.read_text(encoding="utf-8"))
    assert result["fallback"] is True
    assert result["model_version"] == "cosine-baseline"

    site_dir = tmp_path / "site"
    publish_args = Namespace(
        data_dir=str(data_dir),
        embeddings=str(embeddings),
        cluster_output=str(cluster_output),
        site_dir=str(site_dir),
    )
    assert run_publish_command(publish_args) == 0
    stories = json.loads(
        (site_dir / "data" / "stories.json").read_text(encoding="utf-8")
    )
    assert stories["model_version"] == "cosine-baseline"
