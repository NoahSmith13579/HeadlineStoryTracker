from hst.eval.metrics import pair_metrics, raw_ranking_report


def test_raw_ranking_is_not_lowered_by_calibration_ties():
    labels = [1, 0, 1, 0]
    raw = [0.9, 0.2, 0.8, 0.1]
    tied = [0.5, 0.5, 0.5, 0.1]
    cosine = [0.9, 0.85, 0.8, 0.1]
    groups = ["a", ("a", "b"), "b", ("b", "c")]
    report = raw_ranking_report(labels, {"model": raw}, cosine, groups, n_bootstrap=50)["model"]
    assert report["average_precision"] == 1.0
    assert pair_metrics(labels, tied)["average_precision"] < 1.0
    expected = 1.0 - pair_metrics(labels, cosine)["average_precision"]
    assert report["difference_vs_cosine"]["average_precision_difference"] == expected
