import pytest

from hst.models.baseline import tune_cosine_threshold


def test_threshold_tuning_maximizes_f1():
    threshold, metrics = tune_cosine_threshold([1, 1, 0, 0], [0.9, 0.7, 0.4, 0.1])
    assert threshold == 0.7
    assert metrics["f1"] == 1.0


@pytest.mark.parametrize(("labels", "scores"), [([], []), ([1], [0.2, 0.3])])
def test_threshold_tuning_rejects_invalid_input(labels, scores):
    with pytest.raises(ValueError):
        tune_cosine_threshold(labels, scores)
