from datetime import UTC, datetime

import numpy as np

from hst.eval.drift import unsupervised_drift_signals
from hst.eval.learning_curve import learning_curve_experiment
from hst.labeling.select import select_active_pairs
from hst.labeling.weak import weak_positive_pairs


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


def test_weak_positive_pairs_are_deterministic_and_marked_training_only():
    now = datetime(2026, 12, 8, tzinfo=UTC)
    headlines = [
        {
            "id": "1111111111111111",
            "title_clean": "Government approves recovery plan",
            "url_canonical": "https://example.com/news/recovery-plan",
            "dup_of": None,
        },
        {
            "id": "2222222222222222",
            "title_clean": "Government approves recovery plan",
            "url_canonical": "https://wire.example/recovery-plan",
            "dup_of": "1111111111111111",
        },
    ]
    weak = weak_positive_pairs(headlines, labeled_at=now)
    assert weak
    assert all(row["label_source"] == "weak" for row in weak)
    assert all(row["label"] == 1 for row in weak)


def test_learning_curve_and_drift_blocks_have_expected_shapes():
    features = np.asarray([
        [0.1], [0.2], [0.8], [0.9],
        [0.15], [0.85], [0.25], [0.75],
    ])
    labels = [0, 0, 1, 1, 0, 1, 0, 1]
    pairs = [
        {"a_id": f"a{index}", "b_id": f"b{index}"}
        for index in range(8)
    ]
    story_by_headline = {}
    for index, pair in enumerate(pairs):
        story = f"s{index % 4}"
        story_by_headline[pair["a_id"]] = story
        story_by_headline[pair["b_id"]] = story
    curve = learning_curve_experiment(
        features,
        labels,
        pairs,
        story_by_headline,
        fractions=(0.25, 0.50, 1.00),
        repeats=2,
    )
    assert set(curve["random"]) == {"0.25", "0.5", "1.0"}
    assert set(curve["uncertainty"]) == set(curve["random"])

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
