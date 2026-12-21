import csv
import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from hst.__main__ import (
    run_labeling_agreement_sample_command,
    run_labeling_snapshot_command,
)
from hst.eval.agreement import (
    agreement_metrics,
    cohens_kappa,
    sample_agreement_pairs,
    write_disagreements,
)
from hst.eval.metrics import (
    bootstrap_by_story,
    bootstrap_clusters_by_story,
    cluster_metrics,
    pair_metrics,
)
from hst.eval.run_eval import blocking_recall_metrics, update_metrics_file
from hst.eval.splits import group_split, temporal_split
from hst.labeling.export import export_story_pairs
from hst.labeling.io import read_jsonl, write_jsonl
from hst.labeling.seed import seed_stories
from hst.labeling.snapshot import select_snapshot
from hst.schemas import (
    AgreementRelabel,
    BlockingCandidate,
    HeadlineRecord,
    PairLabel,
    make_pair_id,
)


def _pair(a_id, b_id, label):
    return PairLabel(
        pair_id=make_pair_id(a_id, b_id),
        a_id=min(a_id, b_id),
        b_id=max(a_id, b_id),
        label=label,
        ambiguous=False,
        label_source="human_story",
        round=1,
        labeled_at="2026-11-20T12:00:00Z",
    ).model_dump(mode="json")


def _headline(headline_id, published_at, source_id="wire"):
    return {
        "id": headline_id,
        "source_id": source_id,
        "title_raw": f"Headline {headline_id}",
        "title_clean": f"Headline {headline_id}",
        "url": f"https://example.com/{headline_id}",
        "url_canonical": f"https://example.com/{headline_id}",
        "published_at": published_at,
        "published_at_source": "feed",
        "first_seen_at": published_at,
        "lang": "en",
        "dup_of": None,
    }


def test_snapshot_is_reproducible_and_balanced_by_day_and_source():
    dates = [date(2026, 10, 5), date(2026, 10, 12)]
    records = []
    for day in dates:
        for source in ("wire", "local"):
            for index in range(2):
                timestamp = datetime.combine(day, datetime.min.time(), UTC)
                records.append(_headline(
                    f"{day:%m%d}{source[0]}{index}",
                    timestamp.isoformat().replace("+00:00", "Z"),
                    source,
                ))
    selected = select_snapshot(
        records,
        dates[0],
        dates[-1],
        limit=8,
        minimum=8,
        minimum_weeks=2,
    )
    assert len(selected) == 8
    assert selected == select_snapshot(
        records,
        dates[0],
        dates[-1],
        limit=8,
        minimum=8,
        minimum_weeks=2,
    )
    assert {record["source_id"] for record in selected} == {"wire", "local"}
    assert {datetime.fromisoformat(record["published_at"].replace("Z", "+00:00")).date()
            for record in selected} == set(dates)


def test_snapshot_rejects_insufficient_week_coverage():
    records = [
        _headline(
            "a",
            datetime(2026, 10, 5, tzinfo=UTC).isoformat(),
        ),
    ]
    with pytest.raises(ValueError, match="at least 2 ISO weeks"):
        select_snapshot(
            records,
            date(2026, 10, 1),
            date(2026, 10, 31),
            minimum=1,
        )


def test_snapshot_cli_writes_800_validated_headlines(tmp_path):
    data_dir = tmp_path / "data"
    headline_dir = data_dir / "headlines"
    dates = [date(2026, 10, 5), date(2026, 10, 12)]
    for week_index, day in enumerate(dates):
        timestamp = datetime.combine(day, datetime.min.time(), UTC)
        records = [
            _headline(
                f"{week_index * 400 + index:016x}",
                timestamp.isoformat().replace("+00:00", "Z"),
                f"source-{index % 4}",
            )
            for index in range(400)
        ]
        write_jsonl(
            headline_dir / f"{day.isoformat()}.jsonl",
            records,
            HeadlineRecord,
        )
    output = tmp_path / "snapshot.jsonl"
    result = run_labeling_snapshot_command(SimpleNamespace(
        data_dir=str(data_dir),
        start=dates[0].isoformat(),
        end=dates[-1].isoformat(),
        limit=1000,
        output=str(output),
    ))
    snapshot = read_jsonl(output, HeadlineRecord)
    assert result == 0
    assert len(snapshot) == 800


def test_seed_stories_runs_the_cosine_baseline(monkeypatch, tmp_path):
    records = [
        _headline(
            f"{index:016x}",
            datetime(2026, 10, 1, 12, index, tzinfo=UTC).isoformat(),
        )
        for index in range(3)
    ]
    monkeypatch.setattr(
        "hst.labeling.seed.encode_titles",
        lambda titles, cache: np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]]),
    )
    stories, candidates = seed_stories(
        records,
        str(tmp_path / "cache.json"),
        k=1,
        tau=0.65,
    )
    assert len(stories) == 2
    assert sum(len(story["headline_ids"]) for story in stories) == 3
    assert candidates


def test_story_export_labels_candidates_and_excludes_roundups():
    stories = [
        {"story_id": "one", "headline_ids": ["a", "b"]},
        {"story_id": "two", "headline_ids": ["c", "d"]},
        {"story_id": "roundup", "headline_ids": ["e"], "roundup": True},
    ]
    candidates = [
        {"a_id": "a", "b_id": "b", "cosine": 0.9, "time_gap_hours": 1},
        {"a_id": "c", "b_id": "d", "cosine": 0.8, "time_gap_hours": 1},
        {"a_id": "a", "b_id": "c", "cosine": 0.95, "time_gap_hours": 1},
        {"a_id": "c", "b_id": "e", "cosine": 0.99, "time_gap_hours": 1},
    ]
    pairs = export_story_pairs(
        stories,
        candidates,
        ["a", "b", "c", "d", "e"],
        labeled_at=datetime(2026, 11, 20, tzinfo=UTC),
    )
    by_ids = {(pair["a_id"], pair["b_id"]): pair for pair in pairs}
    assert by_ids[("a", "b")]["label"] == 1
    assert by_ids[("c", "d")]["label"] == 1
    assert by_ids[("a", "c")]["label"] == 0
    assert all("e" not in (pair["a_id"], pair["b_id"]) for pair in pairs)
    assert all(PairLabel.model_validate(pair) for pair in pairs)


def test_story_export_requires_complete_nonoverlapping_annotations():
    stories = [
        {"story_id": "one", "headline_ids": ["a", "b"]},
        {"story_id": "two", "headline_ids": ["b"]},
    ]
    with pytest.raises(ValueError, match="multiple story labels"):
        export_story_pairs(stories, [], ["a", "b"])
    with pytest.raises(ValueError, match="no story label"):
        export_story_pairs([{"story_id": "one", "headline_ids": ["a"]}], [], ["a", "b"])


def test_pair_metrics_match_hand_computed_fixture():
    result = pair_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1])
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["pr_curve"][-1]["recall"] == 1


def test_cluster_metrics_match_hand_computed_fixture():
    result = cluster_metrics(["a", "a", "b", "b"], ["x", "x", "x", "y"])
    assert result["b_cubed_precision"] == pytest.approx(2 / 3)
    assert result["b_cubed_recall"] == pytest.approx(3 / 4)
    assert result["b_cubed_f1"] == pytest.approx(12 / 17)
    assert result["ari"] == pytest.approx(0)
    assert result["v_measure"] == pytest.approx(0.3437, abs=0.001)


def test_story_bootstrap_is_deterministic_and_groups_pairs():
    args = ([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.2], ["a", "a", "b", "b"])
    first = bootstrap_by_story(*args, n_bootstrap=100, seed=7)
    second = bootstrap_by_story(*args, n_bootstrap=100, seed=7)
    assert first == second
    assert first["n_stories"] == 2
    assert first["n"] == 4
    assert first["f1_ci"][0] <= first["f1_ci"][1]


def test_story_bootstrap_supports_pairs_between_distinct_stories():
    result = bootstrap_by_story(
        [0],
        [0.2],
        [("story-a", "story-b")],
        n_bootstrap=100,
        seed=5,
    )
    assert result["n_stories"] == 2
    assert 0 < result["n_bootstrap_valid"] < 100


def test_cluster_bootstrap_reports_intervals_by_story():
    result = bootstrap_clusters_by_story(
        ["a", "a", "b", "b"],
        ["x", "x", "x", "y"],
        ["a", "a", "b", "b"],
        n_bootstrap=100,
        seed=3,
    )
    assert result["n_stories"] == 2
    assert result["b_cubed_f1_ci"][0] <= result["b_cubed_f1_ci"][1]


def _merge_error_partition():
    # 30 stories of size 3; ten predicted clusters wrongly merge two stories each.
    y_true, y_pred = [], []
    for story in range(30):
        cluster = story // 2 if story < 20 else story
        y_true.extend([f"s{story}"] * 3)
        y_pred.extend([f"c{cluster}"] * 3)
    return y_true, y_pred


def test_cluster_bootstrap_interval_contains_estimate_with_merge_errors():
    # Story-at-a-time resampling dropped cross-story merge errors and merged duplicate
    # copies, putting the observed ARI below its whole interval.
    y_true, y_pred = _merge_error_partition()
    result = bootstrap_clusters_by_story(y_true, y_pred, y_true, n_bootstrap=300, seed=1337)
    observed = cluster_metrics(y_true, y_pred)
    for metric in ("ari", "b_cubed_f1"):
        low, high = result[f"{metric}_ci"]
        assert low <= observed[metric] <= high, metric


def test_cluster_bootstrap_keeps_merge_errors_between_matching_copies():
    # Two stories wrongly merged: every resample that draws both keeps the merge error.
    result = bootstrap_clusters_by_story(
        ["a"] * 2 + ["b"] * 2,
        ["x"] * 4,
        ["a"] * 2 + ["b"] * 2,
        n_bootstrap=200,
        seed=3,
    )
    assert result["b_cubed_precision_ci"][0] < 1.0


def test_group_split_keeps_stories_on_one_side_and_drops_crossing_pairs():
    pairs = [
        {"pair_id": "ab", "a_id": "a", "b_id": "b"},
        {"pair_id": "ac", "a_id": "a", "b_id": "c"},
        {"pair_id": "cd", "a_id": "c", "b_id": "d"},
        {"pair_id": "ef", "a_id": "e", "b_id": "f"},
    ]
    split = group_split(
        pairs,
        {"a": "one", "b": "one", "c": "two", "d": "two", "e": "three", "f": "three"},
        test_fraction=1 / 3,
    )
    assert set(split["train_story_ids"]).isdisjoint(split["test_story_ids"])
    story_by_headline = {
        "a": "one",
        "b": "one",
        "c": "two",
        "d": "two",
        "e": "three",
        "f": "three",
    }
    for pair in split["train"]:
        assert story_by_headline[pair["a_id"]] in split["train_story_ids"]
        assert story_by_headline[pair["b_id"]] in split["train_story_ids"]
    for pair in split["test"]:
        assert story_by_headline[pair["a_id"]] in split["test_story_ids"]
        assert story_by_headline[pair["b_id"]] in split["test_story_ids"]
    assert all(
        (story_by_headline[pair["a_id"]] in split["train_story_ids"])
        != (story_by_headline[pair["b_id"]] in split["train_story_ids"])
        for pair in split["excluded"]
    )


def test_temporal_split_drops_pairs_across_cutoff():
    pairs = [
        {"a_id": "old-a", "b_id": "old-b"},
        {"a_id": "new-a", "b_id": "new-b"},
        {"a_id": "old-a", "b_id": "new-a"},
    ]
    split = temporal_split(
        pairs,
        {
            "old-a": "2026-10-01T10:00:00Z",
            "old-b": "2026-10-02T10:00:00Z",
            "new-a": "2026-10-10T10:00:00Z",
            "new-b": "2026-10-11T10:00:00Z",
        },
        date(2026, 10, 5),
    )
    assert split["train"] == [pairs[0]]
    assert split["test"] == [pairs[1]]
    assert split["excluded"] == [pairs[2]]


def test_blocking_recall_has_story_bootstrap_interval():
    stories = [
        {"story_id": "one", "headline_ids": ["a", "b", "c"]},
        {"story_id": "roundup", "headline_ids": ["d", "e"], "roundup": True},
    ]
    candidates = [
        {"a_id": "a", "b_id": "b", "cosine": 0.9, "time_gap_hours": 1},
        {"a_id": "a", "b_id": "c", "cosine": 0.8, "time_gap_hours": 1},
    ]
    result = blocking_recall_metrics(stories, candidates, n_bootstrap=100, seed=1)
    assert result["value"] == pytest.approx(2 / 3)
    assert result["ci_95"] == pytest.approx([2 / 3, 2 / 3])
    assert result["n"] == 3


def test_agreement_sampling_hides_gold_labels_and_scores():
    pairs = [
        _pair("a", "b", 1),
        _pair("c", "d", 1),
        _pair("a", "c", 0),
        _pair("b", "d", 0),
    ]
    candidates = [
        {"a_id": "a", "b_id": "c", "cosine": 0.9, "time_gap_hours": 1},
        {"a_id": "b", "b_id": "d", "cosine": 0.8, "time_gap_hours": 1},
    ]
    sampled = sample_agreement_pairs(pairs, candidates, per_class=1, seed=3)
    assert len(sampled) == 2
    assert all(row["label"] is None and not row["ambiguous"] for row in sampled)
    assert all("cosine" not in row for row in sampled)
    assert all(AgreementRelabel.model_validate(row) for row in sampled)


def test_agreement_sampling_excludes_previous_pairs():
    pairs = [
        _pair("a", "b", 1),
        _pair("c", "d", 1),
        _pair("e", "f", 0),
        _pair("g", "h", 0),
    ]
    candidates = [
        {"a_id": "e", "b_id": "f", "cosine": 0.9, "time_gap_hours": 1},
        {"a_id": "g", "b_id": "h", "cosine": 0.8, "time_gap_hours": 1},
    ]
    previous_pair_ids = {pairs[0]["pair_id"], pairs[2]["pair_id"]}
    sampled = sample_agreement_pairs(
        pairs,
        candidates,
        per_class=1,
        seed=7,
        exclude_pair_ids=previous_pair_ids,
    )
    assert len(sampled) == 2
    assert previous_pair_ids.isdisjoint(row["pair_id"] for row in sampled)


def test_agreement_sample_command_reads_exclusions_from_jsonl(tmp_path):
    pairs = [
        _pair("a", "b", 1),
        _pair("c", "d", 1),
        _pair("e", "f", 0),
        _pair("g", "h", 0),
    ]
    candidates = [
        {"a_id": "e", "b_id": "f", "cosine": 0.9, "time_gap_hours": 1},
        {"a_id": "g", "b_id": "h", "cosine": 0.8, "time_gap_hours": 1},
    ]
    excluded = [
        {
            "pair_id": pairs[0]["pair_id"],
            "a_id": pairs[0]["a_id"],
            "b_id": pairs[0]["b_id"],
        },
        {
            "pair_id": pairs[2]["pair_id"],
            "a_id": pairs[2]["a_id"],
            "b_id": pairs[2]["b_id"],
        },
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"
    excluded_path = tmp_path / "excluded.jsonl"
    output_path = tmp_path / "sample.jsonl"
    write_jsonl(pairs_path, pairs, PairLabel)
    write_jsonl(candidates_path, candidates, BlockingCandidate)
    write_jsonl(excluded_path, excluded, AgreementRelabel)

    result = run_labeling_agreement_sample_command(SimpleNamespace(
        pairs=str(pairs_path),
        candidates=str(candidates_path),
        output=str(output_path),
        per_class=1,
        seed=7,
        exclude=str(excluded_path),
    ))

    sampled = read_jsonl(output_path, AgreementRelabel)
    assert result == 0
    assert {row["pair_id"] for row in sampled} == {
        pairs[1]["pair_id"],
        pairs[3]["pair_id"],
    }


def test_cohens_kappa_matches_hand_computed_fixture():
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert cohens_kappa([1, 1], [1, 1]) is None


def test_agreement_metrics_and_disagreement_csv(tmp_path):
    gold = [_pair("a", "b", 1), _pair("c", "d", 0)]
    relabels = [
        {
            "pair_id": gold[0]["pair_id"],
            "a_id": "a",
            "b_id": "b",
            "label": 1,
        },
        {
            "pair_id": gold[1]["pair_id"],
            "a_id": "c",
            "b_id": "d",
            "label": 1,
        },
    ]
    result = agreement_metrics(gold, relabels, n_bootstrap=100, seed=2)
    assert result["raw_agreement"] == pytest.approx(0.5)
    assert result["cohens_kappa"] == pytest.approx(0)
    assert result["raw_agreement_ci"] == pytest.approx([0, 1])
    output = tmp_path / "disagreements.csv"
    write_disagreements(output, gold, relabels)
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["pair_id"] == gold[1]["pair_id"]


def test_metrics_update_preserves_other_blocks(tmp_path):
    path = tmp_path / "metrics.json"
    update_metrics_file(path, "blocking_recall", {"value": 0.7, "ci_95": [0.5, 0.9]})
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["blocking_recall"]["value"] == 0.7
    assert result["agreement"] is None
