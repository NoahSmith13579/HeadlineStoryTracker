import json

import numpy as np
import pytest
from test_phase8_retraining import _temporal_fixture

from hst.drift_trends import (
    add_weekly_centroid,
    out_of_vocabulary_rate,
    update_drift_trends,
    weekly_drift_trends,
)
from hst.eval.pair import latest_week_evaluation
from hst.eval.temporal import temporal_drift_experiment
from hst.eval.weak_ablation import filter_weak_pairs
from hst.eval.weekly import (
    WEEKLY_STORY_PREFIX,
    WeeklyBundles,
    split_weekly_for_candidate,
    weekly_story_map,
)
from hst.health import attach_drift_trends
from hst.schemas import make_pair_id


def _pair(a, b, label, sampling="random", ambiguous=False, source="active"):
    first, second = sorted((a, b))
    return {
        "pair_id": make_pair_id(first, second),
        "a_id": first,
        "b_id": second,
        "label": None if ambiguous else label,
        "ambiguous": ambiguous,
        "label_source": source,
        "sampling": sampling,
    }


def _bundles():
    pairs = {
        "W51": [_pair("a1", "a2", 1), _pair("a1", "a3", 0, "uncertain"),
                _pair("a2", "a3", 0, ambiguous=True), _pair("g1", "a4", 1)],
        "W52": [_pair("b1", "b2", 1), _pair("b1", "b3", 0, "uncertain"),
                _pair("b2", "b3", 0)],
    }
    bundles = WeeklyBundles()
    for week, rows in pairs.items():
        for pair in rows:
            bundles.pairs.append(pair)
            bundles.week_by_pair[pair["pair_id"]] = f"2026-{week}"
    bundles.story_by_headline = {"a1": "s_1", "a2": "s_1", "b1": "s_2", "b2": "s_2"}
    return bundles


def test_weekly_split_trains_on_earlier_weeks_and_holds_out_the_latest_week():
    split = split_weekly_for_candidate(_bundles(), excluded_headline_ids={"g1"})
    assert split["latest_week"] == "2026-W52"
    assert split["training_weeks"] == ["2026-W51"]
    # Ambiguous labels are unusable and pairs touching held-out gold headlines are dropped.
    assert {pair["a_id"] + pair["b_id"] for pair in split["training_pairs"]} == {"a1a2", "a1a3"}
    assert split["dropped_for_gold_overlap"] == 1
    # Only the latest week's random arm is the audit; its uncertainty labels train nothing yet.
    assert sorted(pair["a_id"] + pair["b_id"] for pair in split["audit_pairs"]) == ["b1b2", "b2b3"]


def test_weekly_story_ids_are_namespaced_away_from_gold_ids():
    mapping = weekly_story_map(_bundles())
    assert mapping["a1"] == f"{WEEKLY_STORY_PREFIX}s_1"


class _Extractor:
    def matrix(self, pairs, **_):
        return np.asarray([[float(pair["label"])] for pair in pairs])


class _Model:
    def predict_proba(self, features):
        return np.asarray(features)[:, 0] * 0.8 + 0.1


class _Calibrator:
    def predict(self, scores):
        return np.asarray(scores)


def test_latest_week_evaluation_scores_candidate_and_cosine_on_the_same_audit():
    audit = [_pair("x1", "x2", 1), _pair("x1", "x3", 0), _pair("x4", "x5", 1),
             _pair("x3", "x5", 0)]
    stories = {"x1": "s1", "x2": "s1", "x3": "s2", "x4": "s3", "x5": "s3"}
    embeddings = {key: np.asarray([1.0, 0.0]) for key in stories}
    bundle = {"extractor": _Extractor(), "lightgbm_model": _Model(), "calibrator": _Calibrator()}
    result = latest_week_evaluation(
        bundle, audit, stories, embeddings, embeddings, week="2026-W52", n_bootstrap=50
    )
    assert result["status"] == "computed"
    assert result["lightgbm_calibrated"]["value"] == pytest.approx(1.0)
    assert result["difference_vs_cosine"]["average_precision_difference"] == pytest.approx(
        result["lightgbm_calibrated"]["value"] - result["cosine_baseline"]["value"]
    )


def test_latest_week_evaluation_skips_single_class_audits():
    result = latest_week_evaluation(
        {}, [_pair("x1", "x2", 0)], {}, {}, {}, week="2026-W52", n_bootstrap=10
    )
    assert result["status"] == "skipped"


def test_temporal_drift_can_evaluate_every_labeled_pair_for_gold_weeks():
    pairs, week_by_pair, story_pairs_by_id, feature_rows = _temporal_fixture()
    report = temporal_drift_experiment(
        pairs,
        week_by_pair,
        story_pairs_by_id,
        lambda train_indices: np.asarray(feature_rows),
        n_bootstrap=50,
        evaluation_sampling=None,
    )
    # W02 has one uncertainty-sampled pair; gold-week evaluation includes it.
    assert report["protocols"]["frozen"]["weeks"]["2026-W02"]["n"] == 4
    assert report["evaluation_sampling"] == "all"


def test_weak_pairs_are_filtered_to_training_only_use():
    weak = [
        _pair("h1", "h2", 1, source="weak"),
        _pair("h1", "h3", 1, source="weak"),
        _pair("h4", "t1", 1, source="weak"),
        _pair("h1", "zz", 1, source="weak"),
        _pair("h1", "h2", 1, source="weak"),
    ]
    kept, dropped = filter_weak_pairs(
        weak,
        gold_pair_ids={weak[1]["pair_id"]},
        excluded_headline_ids={"t1"},
        headline_ids={"h1", "h2", "h3", "h4", "t1"},
    )
    assert [pair["pair_id"] for pair in kept] == [weak[0]["pair_id"]]
    assert dropped == {
        "already_gold_labeled": 1,
        "touches_held_out_headline": 1,
        "outside_snapshot": 1,
    }


def test_out_of_vocabulary_rate_counts_unique_casefolded_tokens():
    assert out_of_vocabulary_rate(iter(["Storm hits", "storm Ends"]), {"storm"}) == pytest.approx(
        2 / 3
    )
    assert out_of_vocabulary_rate([], {"storm"}) is None


def test_weekly_centroids_ignore_a_repeated_run(tmp_path):
    add_weekly_centroid(tmp_path, "2026-12-21T10:00:00Z", [1.0, 0.0])
    add_weekly_centroid(tmp_path, "2026-12-21T10:00:00Z", [1.0, 0.0])
    centroids = add_weekly_centroid(tmp_path, "2026-12-21T11:00:00Z", [0.0, 1.0])
    assert centroids["2026-W52"]["count"] == 2


def test_weekly_trends_average_signals_and_compare_consecutive_centroids():
    history = [
        {"generated_at": "2026-12-15T10:00:00Z",
         "drift_signals": {"singleton_rate": 0.6, "mean_top_neighbor_cosine": 0.5}},
        {"generated_at": "2026-12-16T10:00:00Z",
         "drift_signals": {"singleton_rate": 0.8, "mean_top_neighbor_cosine": None}},
        {"generated_at": "2026-12-22T10:00:00Z", "drift_signals": {"singleton_rate": 0.7}},
        {"generated_at": "2026-12-22T11:00:00Z"},
    ]
    centroids = {
        "2026-W51": {"sum": [2.0, 0.0], "count": 2},
        "2026-W52": {"sum": [1.0, 1.0], "count": 1},
    }
    trends = weekly_drift_trends(history, centroids)
    assert [row["week"] for row in trends] == ["2026-W51", "2026-W52"]
    assert trends[0]["n_runs"] == 2
    assert trends[0]["singleton_rate"] == pytest.approx(0.7)
    assert trends[0]["mean_top_neighbor_cosine"] == pytest.approx(0.5)
    assert trends[0]["centroid_cosine_to_previous_week"] is None
    assert trends[1]["centroid_cosine_to_previous_week"] == pytest.approx(2 ** -0.5)


def test_drift_trends_are_written_to_state_and_health(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    health = {
        "generated_at": "2026-12-22T10:00:00Z",
        "run": {}, "feeds": [], "quality": {}, "clustering": {},
        "drift_signals": {"singleton_rate": 0.5},
    }
    (state / "health.json").write_text(json.dumps(health), encoding="utf-8")
    (state / "health_history.jsonl").write_text(json.dumps(health) + "\n", encoding="utf-8")
    trends = update_drift_trends(tmp_path, generated_at=health["generated_at"], centroid=[1, 0])
    attach_drift_trends(tmp_path, trends)
    written = json.loads((state / "health.json").read_text(encoding="utf-8"))
    assert written["drift_trends"][0]["week"] == "2026-W52"
    assert json.loads((state / "drift_weekly.json").read_text(encoding="utf-8")) == trends
