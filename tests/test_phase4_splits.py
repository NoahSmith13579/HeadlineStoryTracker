import json
from types import SimpleNamespace

import pytest

from hst.__main__ import run_eval_splits_command
from hst.eval.splits import phase4_splits
from hst.labeling.io import write_jsonl
from hst.schemas import HeadlineRecord, PairLabel, make_pair_id


def _phase4_fixture():
    story_by_headline = {}
    headline_times = {}
    story_headlines = {}
    for index in range(10):
        story_id = f"story-{index:02d}"
        if index < 6:
            dates = ("2026-11-16", "2026-11-17")
        elif index < 9:
            dates = ("2026-11-23", "2026-11-24")
        else:
            dates = ("2026-11-22", "2026-11-24")
        ids = [f"{index * 2:016x}", f"{index * 2 + 1:016x}"]
        story_headlines[story_id] = ids
        for headline_id, published_at in zip(ids, dates, strict=True):
            story_by_headline[headline_id] = story_id
            headline_times[headline_id] = f"{published_at}T12:00:00Z"

    pairs = []
    for _story_id, ids in story_headlines.items():
        pairs.append({
            "pair_id": make_pair_id(*ids),
            "a_id": ids[0],
            "b_id": ids[1],
            "label": 1,
            "ambiguous": False,
            "label_source": "human_story",
            "round": 1,
            "labeled_at": "2026-11-30T12:00:00Z",
        })
    for first, second in ((0, 1), (6, 7), (0, 6), (0, 9)):
        a_id = story_headlines[f"story-{first:02d}"][0]
        b_id = story_headlines[f"story-{second:02d}"][0]
        a_id, b_id = sorted((a_id, b_id))
        pairs.append({
            "pair_id": make_pair_id(a_id, b_id),
            "a_id": a_id,
            "b_id": b_id,
            "label": 0,
            "ambiguous": False,
            "label_source": "human_story",
            "round": 1,
            "labeled_at": "2026-11-30T12:00:00Z",
        })
    return pairs, story_by_headline, headline_times, story_headlines


def test_phase4_splits_are_story_disjoint_and_hold_out_latest_week():
    pairs, story_by_headline, headline_times, _ = _phase4_fixture()
    result = phase4_splits(pairs, story_by_headline, headline_times, seed=7)
    group = result["group"]
    temporal = result["temporal"]

    assert len(group["train_story_ids"]) == 6
    assert len(group["validation_story_ids"]) == 2
    assert len(group["test_story_ids"]) == 2
    assert set(group["train_story_ids"]).isdisjoint(group["validation_story_ids"])
    assert set(group["train_story_ids"]).isdisjoint(group["test_story_ids"])
    assert set(group["validation_story_ids"]).isdisjoint(group["test_story_ids"])
    for split_name in ("train", "validation", "test"):
        allowed = set(group[f"{split_name}_story_ids"])
        for pair in group[split_name]:
            assert story_by_headline[pair["a_id"]] in allowed
            assert story_by_headline[pair["b_id"]] in allowed

    assert result["seed"] == 7
    assert temporal["cutoff"] == "2026-11-22"
    assert temporal["test_period_start"] == "2026-11-23"
    assert "story-09" in temporal["excluded_story_ids"]
    assert set(temporal["train_story_ids"]).isdisjoint(temporal["test_story_ids"])
    for pair in temporal["train"]:
        assert story_by_headline[pair["a_id"]] in temporal["train_story_ids"]
        assert story_by_headline[pair["b_id"]] in temporal["train_story_ids"]
    for pair in temporal["test"]:
        assert story_by_headline[pair["a_id"]] in temporal["test_story_ids"]
        assert story_by_headline[pair["b_id"]] in temporal["test_story_ids"]


def test_phase4_group_split_is_reproducible_and_partitions_pairs():
    args = _phase4_fixture()
    first = phase4_splits(*args[:3], seed=1337)
    second = phase4_splits(*args[:3], seed=1337)
    for key in ("train", "validation", "test", "excluded"):
        assert [row["pair_id"] for row in first["group"][key]] == [
            row["pair_id"] for row in second["group"][key]
        ]
    group = first["group"]
    pair_ids = [
        pair["pair_id"]
        for key in ("train", "validation", "test", "excluded")
        for pair in group[key]
    ]
    assert len(pair_ids) == len(set(pair_ids)) == len(args[0])


def test_phase4_split_cli_writes_both_fixed_split_definitions(tmp_path):
    pairs, story_by_headline, headline_times, story_headlines = _phase4_fixture()
    stories = [
        {
            "story_id": story_id,
            "headline_ids": ids,
            "ambiguous": False,
            "roundup": False,
        }
        for story_id, ids in story_headlines.items()
    ]
    snapshot = [
        {
            "id": headline_id,
            "source_id": "test",
            "title_raw": headline_id,
            "title_clean": headline_id,
            "url": f"https://example.com/{headline_id}",
            "url_canonical": f"https://example.com/{headline_id}",
            "published_at": published_at,
            "published_at_source": "feed",
            "first_seen_at": published_at,
            "lang": "en",
            "dup_of": None,
        }
        for headline_id, published_at in headline_times.items()
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    stories_path = tmp_path / "stories.jsonl"
    snapshot_path = tmp_path / "snapshot.jsonl"
    output_path = tmp_path / "splits.json"
    write_jsonl(pairs_path, pairs, PairLabel)
    write_jsonl(stories_path, stories)
    write_jsonl(snapshot_path, snapshot, HeadlineRecord)

    result = run_eval_splits_command(SimpleNamespace(
        pairs=str(pairs_path),
        stories=str(stories_path),
        snapshot=str(snapshot_path),
        mode="phase4",
        test_fraction=0.2,
        validation_fraction=0.2,
        seed=7,
        cutoff=None,
        output=str(output_path),
    ))

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert result == 0
    assert saved["mode"] == "phase4"
    assert len(saved["group"]["train_story_ids"]) == 6
    assert len(saved["group"]["validation_story_ids"]) == 2
    assert len(saved["group"]["test_story_ids"]) == 2
    assert saved["temporal"]["cutoff"] == "2026-11-22"
    assert saved["temporal"]["test_period_start"] == "2026-11-23"


def test_phase4_split_rejects_empty_partition_fractions():
    pairs, story_by_headline, headline_times, _ = _phase4_fixture()
    with pytest.raises(ValueError, match="less than one"):
        phase4_splits(
            pairs,
            story_by_headline,
            headline_times,
            validation_fraction=0.6,
            test_fraction=0.4,
        )
