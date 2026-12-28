import numpy as np
import pytest

from hst.models.calibrate import Calibrator, fit_calibrator, load_calibrator


def test_fit_calibrator_handles_unsorted_scores_and_preserves_signal():
    labels = [1, 0, 1, 0]
    scores = [0.8, 0.1, 0.6, 0.3]

    calibrator = fit_calibrator(labels, scores)
    predictions = calibrator.predict([0.1, 0.2, 0.5, 0.7])

    assert np.all(np.diff(calibrator.thresholds) > 0)
    assert np.all(np.diff(calibrator.probabilities) >= 0)
    assert predictions[0] == pytest.approx(0.0)
    assert predictions[-1] == pytest.approx(1.0)
    assert predictions[0] < predictions[-1]
    assert np.all(np.diff(predictions) >= 0)


def test_fitted_calibrator_round_trips_through_json(tmp_path):
    fitted = fit_calibrator([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9])
    path = tmp_path / "calibrator.json"
    fitted.save(path)

    loaded = load_calibrator(path)

    assert loaded.to_dict() == fitted.to_dict()
    assert loaded.predict([0.1, 0.9]).tolist() == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize(
    ("thresholds", "probabilities"),
    [
        ([0.5, 0.4], [0.0, 1.0]),
        ([0.1, 0.5], [0.8, 0.2]),
        ([0.1], [1.1]),
    ],
)
def test_calibrator_rejects_invalid_interpolation_knots(thresholds, probabilities):
    with pytest.raises(ValueError):
        Calibrator(thresholds, probabilities)
