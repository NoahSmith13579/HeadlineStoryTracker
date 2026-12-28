import pytest

from hst.eval.live_audit import audit_metrics, live_audit_report, wilson_interval
from hst.eval.weekly import WeeklyBundles


def _bundles(rows):
    """rows: (pair_id, week, sampling, label, predicted_same)."""
    bundles = WeeklyBundles()
    for pair_id, week, sampling, label, same in rows:
        bundles.pairs.append({
            "pair_id": pair_id, "a_id": f"{pair_id}a", "b_id": f"{pair_id}b",
            "label": label, "ambiguous": label is None, "sampling": sampling,
            "label_source": "active",
        })
        bundles.week_by_pair[pair_id] = week
        bundles.story_pairs_by_id[pair_id] = (
            f"{pair_id}s", f"{pair_id}s" if same else f"{pair_id}t"
        )
    return bundles


ROWS = [
    ("p1", "2026-W51", "random", 1, True),
    ("p2", "2026-W51", "random", 1, False),
    ("p3", "2026-W51", "uncertain", 0, True),
    ("p4", "2026-W52", "random", 0, True),
    ("p5", "2026-W52", "random", 1, True),
    ("p6", "2026-W52", "random", None, True),
]


def test_accuracy_uses_only_usable_random_pairs_and_accumulates_by_week():
    report = live_audit_report(_bundles(ROWS), model_version="m", n_bootstrap=50)
    first, second = report["weeks"]
    assert report["n"] == 4
    assert (first["precision"]["value"], first["recall"]["value"]) == (1.0, 0.5)
    assert (second["precision"]["value"], second["recall"]["value"]) == (0.5, 1.0)
    assert second["running"]["precision"]["value"] == pytest.approx(2 / 3)
    assert second["running"] == report["overall"]


def test_uncertain_pairs_only_change_the_calibration_check():
    scores = {pair_id: 0.5 for pair_id, *_ in ROWS}
    plain = live_audit_report(_bundles(ROWS), model_version="m", n_bootstrap=50)
    checked = live_audit_report(
        _bundles(ROWS), model_version="m", n_bootstrap=50, calibration_probabilities=scores
    )
    assert checked["overall"] == plain["overall"]
    assert checked["uncertainty_calibration"]["n"] == 1
    assert checked["uncertainty_calibration"]["observed_frequency"] == 0.0


def test_perfect_precision_keeps_an_informative_interval():
    result = audit_metrics([1, 1, 1], [True] * 3, [("a", "a"), ("b", "b"), ("c", "c")])
    assert result["precision"]["story_bootstrap_ci_95"] == [1.0, 1.0]
    assert result["precision"]["ci_95"][0] < 0.5


def test_undefined_metrics_are_null():
    result = audit_metrics([0], [False], [("a", "b")], n_bootstrap=10)
    assert result["precision"]["value"] is None and result["recall"]["ci_95"] is None
    assert wilson_interval(0, 0) is None


def test_no_random_labels_reports_a_status():
    report = live_audit_report(_bundles(ROWS[2:3]), model_version="m")
    assert report["status"] == "no_random_audit_labels" and report["overall"] is None
