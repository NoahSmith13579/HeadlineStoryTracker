import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[1] / "scripts" / "build_label_review.py"
SPEC = importlib.util.spec_from_file_location("build_label_review", PATH)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def pair(pair_id, a, b, label):
    return {"pair_id": pair_id, "a_id": a, "b_id": b, "label": label, "ambiguous": False}


def test_selection_finds_suspicious_pairs_without_repeating_a_story_pair():
    story_of = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C"}
    pairs = [
        pair("p1", "a1", "b1", 0),
        pair("p2", "a2", "b2", 0),  # same two stories as p1
        pair("p3", "a1", "c1", 0),
        pair("p4", "a1", "a2", 1),
        pair("p5", "b1", "b2", 1),
    ]
    cosine = {"p1": 0.9, "p2": 0.8, "p3": 0.5, "p4": 0.2, "p5": 0.7}
    kwargs = {"n_different": 2, "n_same": 1, "n_random": 0}
    rows = review.select_review(pairs, story_of, cosine, {}, **kwargs)
    assert {row["pair_id"] for row in rows} == {"p1", "p3", "p4"}
    assert rows == review.select_review(pairs[::-1], story_of, cosine, {}, **kwargs)


def test_final_week_cross_encoder_scores_are_not_used():
    rows = [
        {"pair_id": "x", "partition": "train", "cross_encoder_score": 0.1},
        {"pair_id": "x", "partition": "temporal_test", "cross_encoder_score": 0.9},
        {"pair_id": "y", "partition": "temporal_test", "cross_encoder_score": 0.9},
    ]
    assert review.cross_encoder_scores(rows) == {"x": 0.1}
