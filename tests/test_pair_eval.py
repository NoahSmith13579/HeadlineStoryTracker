import pytest

from hst.eval.metrics import bootstrap_average_precision_difference_by_story
from hst.eval.pair import validate_pair_partitions


def _partition_fixture():
    pairs = {
        "train": {"a_id": "a1", "b_id": "a2"},
        "validation": {"a_id": "b1", "b_id": "b2"},
        "test": {"a_id": "c1", "b_id": "c2"},
        "excluded": {"a_id": "a1", "b_id": "c1"},
    }
    story_by_headline = {
        "a1": "story-a",
        "a2": "story-a",
        "b1": "story-b",
        "b2": "story-b",
        "c1": "story-c",
        "c2": "story-c",
    }
    split_payload = {
        "group": {
            "train_pair_ids": ["train"],
            "validation_pair_ids": ["validation"],
            "test_pair_ids": ["test"],
            "excluded_pair_ids": ["excluded"],
            "story_assignment": {
                "story-a": "train",
                "story-b": "validation",
                "story-c": "test",
            },
        },
        "temporal": {
            "train_pair_ids": ["train", "validation"],
            "test_pair_ids": ["test"],
            "excluded_pair_ids": ["excluded"],
            "story_assignment": {
                "story-a": "train",
                "story-b": "train",
                "story-c": "test",
            },
        },
    }
    return pairs, split_payload, story_by_headline


def test_fixed_split_validation_accepts_complete_story_disjoint_partitions():
    pairs, split_payload, story_by_headline = _partition_fixture()

    validate_pair_partitions(pairs, split_payload, story_by_headline)


def test_fixed_split_validation_rejects_pair_leakage():
    pairs, split_payload, story_by_headline = _partition_fixture()
    split_payload["group"]["test_pair_ids"] = ["excluded"]
    split_payload["group"]["excluded_pair_ids"] = ["test"]

    with pytest.raises(ValueError, match="leaks or misassigns"):
        validate_pair_partitions(pairs, split_payload, story_by_headline)


def test_paired_story_bootstrap_reports_reproducible_ap_difference():
    labels = [1, 1, 0, 0]
    reference = [0.1, 0.4, 0.9, 0.8]
    comparison = [0.9, 0.8, 0.1, 0.2]
    groups = ["story-a", "story-b", ("story-a", "story-c"), ("story-b", "story-d")]

    result = bootstrap_average_precision_difference_by_story(
        labels,
        reference,
        comparison,
        groups,
        n_bootstrap=100,
        seed=7,
    )

    assert result["average_precision_difference"] > 0
    assert result["ci_95"][0] > 0
    assert result == bootstrap_average_precision_difference_by_story(
        labels,
        reference,
        comparison,
        groups,
        n_bootstrap=100,
        seed=7,
    )
