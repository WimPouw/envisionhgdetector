"""Combining the predictions of the CNN and LightGBM."""

import numpy as np
import pytest

from envisionhgdetector import CombinedGestureDetector
from envisionhgdetector.combined_detection import combine_predictions
from envisionhgdetector.config_schema import Thresholds
from envisionhgdetector.rendering.label_video import _get_graph_lines
from envisionhgdetector.state import Labels
from envisionhgdetector.utils import create_predictions, get_prediction, postprocess_predictions


def make_results(probabilities):
    labels = [get_prediction(probability, 0.5) for probability in probabilities]
    return postprocess_predictions(create_predictions(len(labels), 25, 1, range(len(labels)), labels, probabilities), 0, 0)


CNN = make_results([0.8, 0.8, np.nan, np.nan, 0.5])
LGBM = make_results([0.4, np.nan, 0.3, np.nan, 0.5])


def test_weighted_mean():
    combined = combine_predictions(CNN, LGBM, cnn_weight=0.5, lgbm_weight=0.5, gesture_threshold=0.5)
    np.testing.assert_allclose(combined["gesture_confidence"], [0.6, 0.8, 0.3, np.nan, 0.5])
    assert list(combined["prediction"] == Labels.GESTURE) == [True, True, False, False, True]
    assert list(combined["prediction_available"]) == [True, True, True, False, True]
    np.testing.assert_allclose(combined["confidence"], [0.6, 0.8, 0.7, np.nan, 0.5])
    np.testing.assert_array_equal(combined["cnn_b_gesture_confidence"], CNN["gesture_confidence"])
    np.testing.assert_array_equal(combined["lightgbm_gesture_confidence"], LGBM["gesture_confidence"])

    weighted = combine_predictions(CNN, LGBM, cnn_weight=1, lgbm_weight=3, gesture_threshold=0.5)
    assert weighted["gesture_confidence"][0] == pytest.approx(0.5)


def test_threshold_decides_the_label():
    combined = combine_predictions(CNN, LGBM, cnn_weight=0.5, lgbm_weight=0.5, gesture_threshold=0.7)
    assert list(combined["prediction"] == Labels.GESTURE) == [False, True, False, False, False]


def test_different_frames_raise_an_error():
    with pytest.raises(ValueError, match="same frames"):
        combine_predictions(CNN, LGBM[:-1], cnn_weight=0.5, lgbm_weight=0.5, gesture_threshold=0.5)


def test_detector_on_landmarks():
    landmarks = np.random.default_rng(0).normal(size=(60, 92)).astype(np.float32)
    thresholds = Thresholds(gesture_threshold=0, min_gap_s=0, min_length_s=0)
    combined = CombinedGestureDetector(thresholds=thresholds).predict_labels_from_landmarks(landmarks, fps=25)
    for column in ("prediction", "cnn_b_prediction"):
        assert (combined[column] == Labels.GESTURE).all()
    with pytest.raises(ValueError, match="weights"):
        CombinedGestureDetector(cnn_weight=0, lgbm_weight=0)


def test_label_video_shows_a_line_per_model():
    combined = combine_predictions(CNN, LGBM, cnn_weight=0.5, lgbm_weight=0.5, gesture_threshold=0.5)
    assert [name for name, _, _ in _get_graph_lines(combined)] == ["CNN", "LightGBM"]
    assert [name for name, _, _ in _get_graph_lines(CNN)] == ["G"]
