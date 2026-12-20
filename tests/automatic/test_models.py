"""How each model turns landmarks into predictions, and the checks when a LightGBM model is loaded."""

import json

import numpy as np
import pytest
import yaml

from envisionhgdetector import GestureDetector
from envisionhgdetector.default_config import DEFAULT_CONFIGS, PRE_BUILT_MODELS_DIR
from envisionhgdetector.features.registry import get_feature_set
from envisionhgdetector.models.lightgbm.model_file import save_model
from envisionhgdetector.state import VALID_MODEL_NAMES, ModelNames


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_predict_from_landmarks(detectors, landmarks, name):
    table = detectors[name].predict_labels_from_landmarks(landmarks, fps=25)
    assert len(table) == len(landmarks)
    # The result of a LightGBM window belongs to its last frame, so the first 4 frames have none
    n_without = 4 if name == ModelNames.LIGHTGBM else 0
    assert table.prediction_available.tolist() == [False] * n_without + [True] * (len(landmarks) - n_without)


@pytest.mark.parametrize("name, n_frames", [(ModelNames.CNN_B, 24), (ModelNames.LIGHTGBM, 4)])
def test_too_few_frames(detectors, landmarks, name, n_frames):
    with pytest.raises(ValueError, match="Too short"):
        detectors[name].predict_labels_from_landmarks(landmarks[:n_frames], fps=25)


def test_cnn_uses_every_second_frame_at_50_fps(detectors, landmarks):
    at_50 = detectors[ModelNames.CNN_B].predict_labels_from_landmarks(landmarks, fps=50)
    at_25 = detectors[ModelNames.CNN_B].predict_labels_from_landmarks(landmarks[::2], fps=25)
    np.testing.assert_allclose(at_50.gesture_confidence, np.repeat(at_25.gesture_confidence, 2), rtol=1e-5)


def test_cnn_majority_vote(detectors, landmarks, monkeypatch):
    model = detectors[ModelNames.CNN_B].model
    monkeypatch.setattr(model.model, "predict", lambda windows, **kwargs: np.array([[0.75], [0.25]]))
    labels, probabilities = model._predict_frames(landmarks[:26], stride=1)  # 26 frames: two windows
    # The first frame is only in window 1, the last only in window 2. The others are in both: a tie is NoGesture
    assert labels.tolist() == ["Gesture"] + ["NoGesture"] * 25
    assert probabilities.tolist() == [0.75] + [0.5] * 24 + [0.25]


@pytest.fixture
def lightgbm_file(detectors, tmp_path):
    """The shipped LightGBM model, saved as a JSON file."""
    model = detectors[ModelNames.LIGHTGBM].model
    path = tmp_path / "model.json"
    save_model(path, model.model, model.scaler, model.gesture_labels, get_feature_set("engineered"), 5, None)
    return path


def test_json_file_gives_the_same_predictions(detectors, landmarks, lightgbm_file):
    expected = detectors[ModelNames.LIGHTGBM].predict_labels_from_landmarks(landmarks, fps=25)
    result = GestureDetector("lightgbm", weights_path=lightgbm_file).predict_labels_from_landmarks(landmarks, fps=25)
    assert result.equals(expected)


@pytest.mark.parametrize("name, value, message", [
    ("set", "world", "feature set"),
    ("version", 0, "version of feature set"),
    ("window_length", 7, "window length"),
    ("target_fps", 25, "target_fps"),
])
def test_model_file_that_does_not_match_the_config(lightgbm_file, name, value, message):
    content = json.loads(lightgbm_file.read_text())
    content["features"][name] = value
    lightgbm_file.write_text(json.dumps(content))
    with pytest.raises(RuntimeError, match=message):
        GestureDetector("lightgbm", weights_path=lightgbm_file)


def test_cnn_weights_that_do_not_match_the_config(tmp_path):
    content = yaml.safe_load((PRE_BUILT_MODELS_DIR / DEFAULT_CONFIGS[ModelNames.CNN_B]).read_text())
    content["model"]["dense_units"] = 64  # the shipped weights have 128
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(RuntimeError, match="Failed to load CNN weights"):
        GestureDetector("cnn_b", config_path=path)
