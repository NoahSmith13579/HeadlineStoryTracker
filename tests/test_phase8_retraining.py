from datetime import UTC, datetime

import numpy as np
import pytest

from hst.eval.drift import (
    drift_metrics,
    enrich_drift_headlines,
    paired_average_precision_difference,
    unsupervised_drift_signals,
)
from hst.eval.learning_curve import learning_curve_experiment
from hst.eval.temporal import temporal_drift_experiment
from hst.labeling.score import build_weekly_candidates
from hst.labeling.select import select_active_pairs
from hst.labeling.weak import weak_positive_pairs
from hst.schemas import make_pair_id


def test_active_selection_returns_uncertain_and_random_capped_pairs():
    candidates = [
        {"a_id": f"{index:016x}", "b_id": f"{index + 10:016x}", "cosine": score}
        for index, score in enumerate((0.49, 0.51, 0.1, 0.9))
    ]
    story_by_headline = {
        candidate[key]: f"story-{index % 2}"
        for index, candidate in enumerate(candidates)
        for key in ("a_id", "b_id")
    }
    selected = select_active_pairs(
        candidates,
        [row["cosine"] for row in candidates],
        story_by_headline=story_by_headline,
        uncertainty_count=2,
        random_count=2,
        max_per_story=2,
        seed=1337,
    )
    assert len(selected) == 4
    assert sum(row["sampling"] == "uncertain" for row in selected) == 2
    assert sum(row["sampling"] == "random" for row in selected) == 2


def test_active_selection_caps_each_endpoint_story_and_requires_probabilities():
    candidates = [
        {"a_id": "a", "b_id": f"b{index}"}
        for index in range(4)
    ]
    story_by_headline = {"a": "shared"}
    story_by_headline.update({f"b{index}": f"story-{index}" for index in range(4)})
    selected = select_active_pairs(
        candidates,
        [0.5] * len(candidates),
        story_by_headline=story_by_headline,
        uncertainty_count=4,
        random_count=0,
        max_per_story=2,
    )
    assert len(selected) == 2
    with pytest.raises(ValueError, match="probabilities"):
        select_active_pairs(candidates[:1], [-0.1])
    excluded = select_active_pairs(
        candidates,
        [0.5] * len(candidates),
        exclude_pair_ids={make_pair_id(candidates[0]["a_id"], candidates[0]["b_id"])},
        uncertainty_count=4,
        random_count=0,
    )
    assert all(
        row["pair_id"] != make_pair_id(candidates[0]["a_id"], candidates[0]["b_id"])
        for row in excluded
    )
    random_a = select_active_pairs(
        candidates,
        [0.1, 0.2, 0.3, 0.4],
        uncertainty_count=0,
        random_count=3,
        seed=17,
    )
    random_b = select_active_pairs(
        candidates,
        [0.9, 0.8, 0.7, 0.6],
        uncertainty_count=0,
        random_count=3,
        seed=17,
    )
    assert {row["pair_id"] for row in random_a} == {
        row["pair_id"] for row in random_b
    }
    random_and_uncertain = select_active_pairs(
        candidates,
        [0.5] * len(candidates),
        story_by_headline={"a": "shared", **{
            f"b{index}": "shared" for index in range(len(candidates))
        }},
        uncertainty_count=1,
        random_count=2,
        max_per_story=1,
        seed=17,
    )
    assert sum(row["sampling"] == "random" for row in random_and_uncertain) == 2
    assert sum(row["sampling"] == "uncertain" for row in random_and_uncertain) == 1


def test_weekly_candidate_builder_returns_candidates_and_complete_story_groups():
    headlines = [
        {
            "id": f"{index:016x}",
            "published_at": "2026-12-14T12:00:00Z",
        }
        for index in range(3)
    ]
    candidates, stories = build_weekly_candidates(
        headlines,
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
        k=1,
        window_hours=24,
        tau=0.5,
    )
    assert candidates
    assert {
        headline_id
        for story in stories
        for headline_id in story["headline_ids"]
    } == {row["id"] for row in headlines}
    assert len({story["story_id"] for story in stories}) == len(stories)


def test_score_candidates_command_writes_id_aligned_outputs(tmp_path, monkeypatch):
    import argparse
    import json

    import hst.config
    import hst.embed
    import hst.inference
    import hst.publish
    from hst.__main__ import run_labeling_score_candidates_command
    from hst.features import FEATURE_NAMES
    from hst.schemas import make_pair_id

    now = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    headlines = [
        {
            "id": f"{index:016x}",
            "source_id": f"outlet-{index}",
            "title_raw": f"Headline {index}",
            "title_clean": f"Headline {index}",
            "url": f"https://example.com/{index}",
            "url_canonical": f"https://example.com/{index}",
            "published_at": now,
            "published_at_source": "feed",
            "first_seen_at": now,
            "lang": "en",
            "dup_of": None,
        }
        for index in range(3)
    ]
    monkeypatch.setattr(hst.config, "load_settings", lambda _path: {
        "window_hours": 72,
        "blocking_k": 1,
        "tau_baseline": 0.5,
    })
    monkeypatch.setattr(hst.publish, "read_headlines", lambda _path: headlines)
    monkeypatch.setattr(
        hst.embed,
        "encode_titles",
        lambda titles, _cache, model_name: np.asarray(
            [[1.0, 0.0] if "all-MiniLM" in model_name else [0.0, 1.0]] * len(titles)
        ),
    )
    monkeypatch.setattr(
        hst.inference,
        "load_gbm_candidate_scorer",
        lambda *_args, **_kwargs: lambda candidates: [0.7] * len(candidates),
    )

    artifacts = {}
    for name in ("gbm.txt", "calibrator.json"):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        artifacts[name] = path
    card_path = tmp_path / "model_card.json"
    card_path.write_text(json.dumps({
        "model_version": "test-gbm",
        "training_data_hash": "train-hash",
        "feature_list": FEATURE_NAMES,
    }), encoding="utf-8")

    paths = {
        "snapshot_output": tmp_path / "headlines.jsonl",
        "candidates_output": tmp_path / "candidates.jsonl",
        "scores_output": tmp_path / "scores.jsonl",
        "stories_output": tmp_path / "stories.jsonl",
        "manifest": tmp_path / "manifest.json",
    }
    args = argparse.Namespace(
        settings="settings.yaml",
        data_dir="data",
        story_state=str(tmp_path / "missing-story-state.json"),
        primary_cache="primary.json",
        secondary_cache="secondary.json",
        primary_model="sentence-transformers/all-MiniLM-L6-v2",
        secondary_model="sentence-transformers/paraphrase-MiniLM-L3-v2",
        model_card=str(card_path),
        bundle_id="run-1",
        gbm=str(artifacts["gbm.txt"]),
        calibrator=str(artifacts["calibrator.json"]),
        gold_snapshot="gold-headlines.jsonl",
        gold_pairs="gold-pairs.jsonl",
        gold_stories="gold-stories.jsonl",
        splits="splits.json",
        **paths,
    )
    assert run_labeling_score_candidates_command(args) == 0

    scores = [
        json.loads(line)
        for line in paths["scores_output"].read_text(encoding="utf-8").splitlines()
    ]
    candidates = [
        json.loads(line)
        for line in paths["candidates_output"].read_text(encoding="utf-8").splitlines()
    ]
    assert len(scores) == len(candidates)
    assert all(
        score["pair_id"] == make_pair_id(score["a_id"], score["b_id"])
        and score["probability"] == 0.7
        and score["model_version"] == "test-gbm"
        for score in scores
    )
    score_manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert score_manifest["model_hash"]
    assert score_manifest["bundle_id"] == "run-1"


def test_import_active_preserves_sampling_and_excludes_ambiguous_labels(tmp_path):
    import argparse
    import json

    from hst.__main__ import run_labeling_import_active_command
    from hst.schemas import make_pair_id

    first = ("a" * 16, "b" * 16)
    second = ("c" * 16, "d" * 16)
    now = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    selected = [
        {
            "pair_id": make_pair_id(*first),
            "a_id": first[0],
            "b_id": first[1],
            "sampling": "random",
        },
        {
            "pair_id": make_pair_id(*second),
            "a_id": second[0],
            "b_id": second[1],
            "sampling": "uncertain",
        },
    ]
    relabels = [
        {**selected[0], "label": 1, "ambiguous": False},
        {**selected[1], "label": None, "ambiguous": True},
    ]
    selected_path = tmp_path / "selected.jsonl"
    relabels_path = tmp_path / "relabels.jsonl"
    snapshot_path = tmp_path / "headlines.jsonl"
    stories_path = tmp_path / "stories.jsonl"
    selected_path.write_text(
        "".join(json.dumps(row) + "\n" for row in selected),
        encoding="utf-8",
    )
    relabels_path.write_text(
        "".join(json.dumps(row) + "\n" for row in relabels),
        encoding="utf-8",
    )
    snapshot_path.write_text(
        "".join(json.dumps({
            "id": headline_id,
            "source_id": "outlet",
            "title_raw": "A story headline",
            "title_clean": "A story headline",
            "url": "https://example.com/story",
            "url_canonical": "https://example.com/story",
            "published_at": now,
            "published_at_source": "feed",
            "first_seen_at": now,
            "lang": "en",
            "dup_of": None,
        }) + "\n" for headline_id in (*first, *second)),
        encoding="utf-8",
    )
    stories_path.write_text(
        "".join(json.dumps({
            "story_id": f"s_{index:08x}",
            "headline_ids": pair,
            "ambiguous": False,
            "roundup": False,
            "reviewed": True,
        }) + "\n" for index, pair in enumerate((first, second))),
        encoding="utf-8",
    )
    weekly_dir = tmp_path / "weekly"
    score_manifest_path = tmp_path / "score-manifest.json"
    score_manifest_path.write_text(json.dumps({
        "bundle_id": "run-1",
        "week": "2026-W50",
    }), encoding="utf-8")
    assert run_labeling_import_active_command(argparse.Namespace(
        selected=str(selected_path),
        relabels=str(relabels_path),
        snapshot=str(snapshot_path),
        stories=str(stories_path),
        score_manifest=str(score_manifest_path),
        weekly_dir=str(weekly_dir),
        round=1,
    )) == 0
    output_path = weekly_dir / "runs" / "run-1" / "labeled_pairs.jsonl"
    labeled = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(labeled) == 1
    assert labeled[0]["sampling"] == "random"
    assert labeled[0]["label_source"] == "active"
    manifest = json.loads(
        (weekly_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert manifest["bundle_id"] == "run-1"


def test_weak_positive_pairs_are_deterministic_and_marked_training_only():
    now = datetime(2026, 12, 8, tzinfo=UTC)
    headlines = [
        {
            "id": "1111111111111111",
            "source_id": "outlet-a",
            "title_clean": "Government approves recovery plan",
            "url_canonical": "https://example.com/news/recovery-plan",
            "dup_of": None,
        },
        {
            "id": "2222222222222222",
            "source_id": "outlet-b",
            "title_clean": "Government approves recovery plan",
            "url_canonical": "https://wire.example/recovery-plan",
            "dup_of": "1111111111111111",
        },
    ]
    weak = weak_positive_pairs(headlines, labeled_at=now)
    assert weak
    assert all(row["label_source"] == "weak" for row in weak)
    assert all(row["label"] == 1 for row in weak)


def test_weak_pairs_skip_slug_collisions_and_out_of_snapshot_dup_targets():
    headlines = [
        {
            "id": "1111111111111111",
            "source_id": "outlet-a",
            "title_clean": "A rescue operation continues",
            "url_canonical": "https://a.example/news",
            "dup_of": None,
        },
        {
            "id": "2222222222222222",
            "source_id": "outlet-b",
            "title_clean": "Markets close higher after trading",
            "url_canonical": "https://b.example/news",
            "dup_of": "3333333333333333",
        },
    ]
    assert weak_positive_pairs(headlines) == []


def test_learning_curve_uses_disjoint_story_partitions_and_excludes_cross_edges():
    pairs = []
    labels = []
    features = []
    story_by_headline = {}
    for index in range(12):
        story = f"story-{index}"
        first, second = f"a{index}", f"b{index}"
        story_by_headline[first] = story
        story_by_headline[second] = story
        pairs.append({"a_id": first, "b_id": second})
        labels.append(1)
        features.append([0.9])
    for first in range(12):
        for second in range(first + 1, 12):
            pairs.append({
                "a_id": f"a{first}",
                "b_id": f"a{second}",
            })
            labels.append(0)
            features.append([0.1])

    curve = learning_curve_experiment(
        np.asarray(features),
        labels,
        pairs,
        story_by_headline,
        fractions=(0.10, 0.25, 0.50, 1.00),
        repeats=5,
    )
    assert set(curve["random"]) == {"0.1", "0.25", "0.5", "1.0"}
    assert set(curve["uncertainty"]) == set(curve["random"])
    assert all(
        repeat["train_test_story_overlap"] == 0
        for repeat in curve["repeat_partitions"]
    )
    assert all(
        repeat["cross_partition_pairs_excluded"] > 0
        for repeat in curve["repeat_partitions"]
    )
    assert all(
        0 <= curve[sampling]["0.1"]["ci_95"][0]
        <= curve[sampling]["0.1"]["ci_95"][1] <= 1
        for sampling in ("random", "uncertainty")
    )

    drift = unsupervised_drift_signals([
        {
            "published_at": "2026-12-01T12:00:00Z",
            "title_clean": "A headline",
            "embedding": [1.0, 0.0],
        },
        {
            "published_at": "2026-12-08T12:00:00Z",
            "title_clean": "Another headline",
            "embedding": [0.0, 1.0],
        },
    ])
    assert len(drift) == 2


def test_weak_label_audit_metric_records_empirical_precision_and_interval():
    from hst.eval.run_eval import weak_label_audit_metrics

    report = weak_label_audit_metrics(
        [
            {"label": 1, "ambiguous": False},
            {"label": 0, "ambiguous": False},
            {"label": None, "ambiguous": True},
        ],
        rule_breakdown={"slug": {"same": 0, "different": 1, "ambiguous": 0}},
        model_version="weak-rule-v1",
    )
    assert report["value"] == 0.5
    assert report["n"] == 2
    assert report["n_ambiguous_or_unlabeled"] == 1
    assert report["ci_95"][0] < report["value"] < report["ci_95"][1]


def test_drift_metrics_use_story_bootstrap_without_placeholder_overall_interval():
    report = drift_metrics(
        {"2026-W01": [0.1, 0.9, 0.2, 0.8]},
        {"2026-W01": [0, 1, 0, 1]},
        {"2026-W01": [("s1", "s1"), ("s2", "s2"), ("s1", "s2"), ("s2", "s3")]},
        n_bootstrap=100,
    )
    assert report["weeks"]["2026-W01"]["ci_95"][0] <= 1.0
    assert report["interval_method"] == "story_bootstrap"
    assert "ci_95" not in report


def test_drift_headline_enrichment_computes_weekly_neighbor_and_cluster_signals():
    headlines = [
        {
            "id": "a",
            "published_at": "2026-12-01T12:00:00Z",
            "title_clean": "First event",
        },
        {
            "id": "b",
            "published_at": "2026-12-02T12:00:00Z",
            "title_clean": "First event update",
        },
        {
            "id": "c",
            "published_at": "2026-12-08T12:00:00Z",
            "title_clean": "Other event",
        },
    ]
    enriched = enrich_drift_headlines(
        headlines,
        [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]],
        {"a": "event", "b": "event", "c": "other"},
    )
    assert enriched[0]["top_neighbor_cosine"] == pytest.approx(0.8)
    assert enriched[0]["cluster_size"] == 2
    assert enriched[0]["singleton"] is False
    assert enriched[2]["top_neighbor_cosine"] is None


def _temporal_fixture():
    pairs = []
    stories = {}
    week_by_pair = {}
    story_pairs_by_id = {}
    feature_rows = []
    for week_index, week in enumerate(("2026-W01", "2026-W02", "2026-W03")):
        ids = [f"{week_index}{index:015x}" for index in range(4)]
        stories.update({
            ids[0]: f"{week}-story-a",
            ids[1]: f"{week}-story-a",
            ids[2]: f"{week}-story-b",
            ids[3]: f"{week}-story-b",
        })
        week_pairs = [
            (ids[0], ids[1], 1),
            (ids[2], ids[3], 1),
            (ids[0], ids[2], 0),
            (ids[1], ids[3], 0),
        ]
        for first, second, label in week_pairs:
            pair_id = make_pair_id(first, second)
            pairs.append({
                "pair_id": pair_id,
                "a_id": min(first, second),
                "b_id": max(first, second),
                "label": label,
                "label_source": "active",
                "sampling": (
                    "uncertain"
                    if week_index == 1 and label == 0 and first == ids[1]
                    else "random"
                ),
                "ambiguous": False,
            })
            week_by_pair[pair_id] = week
            story_pairs_by_id[pair_id] = (stories[first], stories[second])
            feature_rows.append([int(pair_id[:4], 16) / 65535])
    return pairs, week_by_pair, story_pairs_by_id, feature_rows


def test_temporal_drift_compares_prior_week_windows_and_random_audits_only():
    pairs, week_by_pair, story_pairs_by_id, feature_rows = _temporal_fixture()
    calls = []

    def feature_factory(train_indices):
        calls.append(tuple(train_indices))
        return np.asarray(feature_rows)

    report = temporal_drift_experiment(
        pairs,
        week_by_pair,
        story_pairs_by_id,
        feature_factory,
        rolling_weeks=2,
        n_bootstrap=100,
    )
    assert report["status"] == "computed"
    assert set(report["protocols"]["frozen"]["weeks"]) == {"2026-W02", "2026-W03"}
    assert report["protocols"]["frozen"]["weeks"]["2026-W02"]["n"] == 3
    assert report["protocols"]["frozen"]["weeks"]["2026-W03"]["training_weeks"] == [
        "2026-W01",
    ]
    assert report["protocols"]["rolling"]["weeks"]["2026-W03"]["training_weeks"] == [
        "2026-W01",
        "2026-W02",
    ]
    assert report["protocols"]["expanding"]["weeks"]["2026-W03"]["n_training_pairs"] == 8
    assert calls
    assert "baseline" not in report


def test_temporal_drift_scores_baseline_and_paired_differences_on_same_audits():
    pairs, week_by_pair, story_pairs_by_id, feature_rows = _temporal_fixture()
    # A perfect baseline: its PR-AUC is 1 on every audit week.
    baseline = [0.9 if pair["label"] == 1 else 0.1 for pair in pairs]
    report = temporal_drift_experiment(
        pairs,
        week_by_pair,
        story_pairs_by_id,
        lambda train_indices: np.asarray(feature_rows),
        rolling_weeks=2,
        n_bootstrap=100,
        baseline_scores=baseline,
    )
    baseline_weeks = report["baseline"]["weeks"]
    # The untrained baseline is scored on every audit week, including the first.
    assert set(baseline_weeks) == {"2026-W01", "2026-W02", "2026-W03"}
    assert baseline_weeks["2026-W02"]["n"] == 3
    assert all(week["value"] == pytest.approx(1.0) for week in baseline_weeks.values())
    for protocol in ("frozen", "rolling", "expanding"):
        for week, metrics in report["protocols"][protocol]["weeks"].items():
            difference = metrics["difference_vs_cosine"]
            assert difference["n"] == baseline_weeks[week]["n"]
            assert difference["average_precision_difference"] == pytest.approx(
                metrics["value"] - baseline_weeks[week]["value"]
            )
            low, high = difference["ci_95"]
            assert low <= high <= 1e-12


def test_temporal_drift_rejects_misaligned_baseline_scores():
    pairs, week_by_pair, story_pairs_by_id, feature_rows = _temporal_fixture()
    with pytest.raises(ValueError, match="one finite score per pair"):
        temporal_drift_experiment(
            pairs,
            week_by_pair,
            story_pairs_by_id,
            lambda train_indices: np.asarray(feature_rows),
            baseline_scores=[0.5],
        )


def test_paired_average_precision_difference_is_zero_for_identical_scores():
    result = paired_average_precision_difference(
        [0.9, 0.2, 0.8, 0.3],
        [0.9, 0.2, 0.8, 0.3],
        [1, 0, 1, 0],
        [("a", "a"), ("a", "b"), ("b", "b"), ("b", "c")],
        n_bootstrap=50,
    )
    assert result["average_precision_difference"] == 0.0
    assert result["ci_95"] == [0.0, 0.0]
    assert result["n_stories"] == 3


def test_learning_curve_refits_features_for_each_training_subset():
    pairs = []
    labels = []
    base_features = []
    story_by_headline = {}
    for index in range(12):
        first, second = f"a{index}", f"b{index}"
        story_by_headline[first] = f"s{index}"
        story_by_headline[second] = f"s{index}"
        pairs.append({"a_id": first, "b_id": second})
        labels.append(1)
        base_features.append([0.9])
    for first in range(12):
        for second in range(first + 1, 12):
            pairs.append({"a_id": f"a{first}", "b_id": f"a{second}"})
            labels.append(0)
            base_features.append([0.1])
    calls = []

    def feature_factory(train_indices):
        calls.append(tuple(train_indices))
        return np.asarray(base_features)

    curve = learning_curve_experiment(
        None,
        labels,
        pairs,
        story_by_headline,
        feature_factory=feature_factory,
        fractions=(0.5, 1.0),
        repeats=2,
    )
    assert curve["classifier"] == "logistic_regression"
    assert calls
