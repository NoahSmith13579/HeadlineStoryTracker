import pytest

from hst.models.gbm import grouped_pair_folds, search_lightgbm


def _story_pair_fixture():
    pairs = []
    story_by_headline = {}
    for story_index in range(10):
        story_id = f"story-{story_index}"
        first_headline = f"headline-a-{story_index}"
        second_headline = f"headline-b-{story_index}"
        story_by_headline[first_headline] = story_id
        story_by_headline[second_headline] = story_id
        pairs.append({
            "a_id": first_headline,
            "b_id": second_headline,
            "label": 1,
        })
    for first in range(10):
        for second in range(first + 1, 10):
            pairs.append({
                "a_id": f"headline-a-{first}",
                "b_id": f"headline-a-{second}",
                "label": 0,
            })
    return pairs, story_by_headline


def test_grouped_pair_folds_keep_both_endpoint_stories_disjoint():
    pairs, story_by_headline = _story_pair_fixture()

    folds = grouped_pair_folds(
        pairs,
        story_by_headline,
        n_splits=5,
        seed=7,
    )

    for train_indices, validation_indices in folds:
        train_stories = {
            story_by_headline[pairs[index][endpoint]]
            for index in train_indices
            for endpoint in ("a_id", "b_id")
        }
        validation_stories = {
            story_by_headline[pairs[index][endpoint]]
            for index in validation_indices
            for endpoint in ("a_id", "b_id")
        }
        assert train_stories.isdisjoint(validation_stories)


def test_lightgbm_search_rejects_more_than_thirty_trials():
    with pytest.raises(ValueError, match="between 1 and 30"):
        search_lightgbm(
            [],
            [],
            [],
            {},
            n_trials=31,
        )
