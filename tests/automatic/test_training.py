"""Training both models for a moment on mock data, and loading the result in inference."""

import json
from dataclasses import replace

import numpy as np
import pytest
from envision_training.cnn_trainer import CNNTrainer, make_train_generator
from envision_training.data import Clips, extract_all_videos, load_structured_dataset
from envision_training.evaluation import evaluate_windows
from envision_training.lgbm_trainer import LGBMTrainer
from envision_training.trainer import exclude_corpora, train_cv, train_final, train_holdout
from generate_mock_data import generate_mock_dataset
from train import CONFIGS_DIR, load_config

from envisionhgdetector import GestureDetector
from envisionhgdetector.config_schema import CNNConfig, LGBMConfig
from envisionhgdetector.default_config import DEFAULT_CONFIGS, PRE_BUILT_MODELS_DIR

WEIGHTS = {"cnn_b": "best_cnn_b.h5", "lightgbm": "best_lightgbm.json"}


@pytest.fixture(scope="module")
def mock_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "mock.npz"
    generate_mock_dataset(path)
    return path


@pytest.fixture(params=[(CNNTrainer, CNNConfig), (LGBMTrainer, LGBMConfig)], ids=["cnn_b", "lightgbm"])
def setup(request, mock_file):
    """A trainer class, and the shipped config with very short training."""
    trainer_class, config_class = request.param
    config = config_class.from_yaml(PRE_BUILT_MODELS_DIR / DEFAULT_CONFIGS[trainer_class.model_name])
    config.data = replace(config.data, npz_path=str(mock_file))
    config.validation = replace(config.validation, n_folds=2, early_stopping_ratio=0.3)
    if config_class is CNNConfig:
        config.training = replace(config.training, epochs=1, steps_per_epoch=2)
    else:
        config.model = replace(config.model, n_estimators=3)
    return trainer_class, config


def load_detector(name, folder):
    return GestureDetector(name, config_path=folder / DEFAULT_CONFIGS[name], weights_path=folder / WEIGHTS[name])


def test_final_model_works_in_inference(setup, tmp_path, landmarks):
    trainer_class, config = setup
    train_final(trainer_class, config, tmp_path, use_wandb=False)
    detector = load_detector(trainer_class.model_name, tmp_path)
    table = detector.predict_labels_from_landmarks(landmarks, fps=25)
    assert table.gesture_confidence.iloc[-1] > 0


@pytest.mark.parametrize("name", ["world_no_visibility", "engineered_no_visibility", "world_window_no_visibility"])
def test_models_without_visibility(name, mock_file, tmp_path, landmarks):
    """Train on the feature set as in the sweep, and check that inference ignores the visibility scores."""
    model_name, trainer_class = ("cnn_b", CNNTrainer) if name == "world_no_visibility" else ("lightgbm", LGBMTrainer)
    config = load_config(model_name, CONFIGS_DIR / f"compare_features_{model_name}.yaml", mock_file, quick=True)
    values = config.sweep["parameters"]["features"]["parameters"]["set"]["values"]
    assert name in values
    config.apply_sweep_values({"features": {"set": name}})
    train_final(trainer_class, config, tmp_path, use_wandb=False)

    detector = load_detector(model_name, tmp_path)
    table = detector.predict_labels_from_landmarks(landmarks, fps=25)
    changed = landmarks.copy()
    changed[:, 3::4] += 5  # x, y, z, visibility
    assert table.gesture_confidence.iloc[-1] > 0
    assert detector.predict_labels_from_landmarks(changed, fps=25).equals(table)
    changed[:, 0::4] *= 5
    assert not detector.predict_labels_from_landmarks(changed, fps=25).equals(table)


def test_same_seed_gives_the_same_model(setup, tmp_path, landmarks):
    trainer_class, config = setup
    tables = []
    for name in ("first", "second"):
        train_final(trainer_class, config, tmp_path / name, use_wandb=False)
        detector = load_detector(trainer_class.model_name, tmp_path / name)
        tables.append(detector.predict_labels_from_landmarks(landmarks, fps=25))
    assert tables[0].equals(tables[1])


def test_inference_gives_the_probabilities_of_training(setup, tmp_path, landmarks):
    trainer_class, config = setup
    trainer = trainer_class(config)
    clips = Clips({"NoGesture": [landmarks], "Gesture": [landmarks + 1]}, {"NoGesture": ["a"], "Gesture": ["a"]}, {"NoGesture": [None], "Gesture": [None]})
    trainer.fit(clips, None, 0, print)
    trainer.save(tmp_path)
    config.to_yaml(tmp_path / DEFAULT_CONFIGS[trainer.model_name])

    window = landmarks[:config.features.window_length]  # one window, so one probability
    _, expected, _ = trainer.predict(Clips({"Gesture": [window]}, {"Gesture": ["a"]}, {"Gesture": [None]}))
    table = load_detector(trainer.model_name, tmp_path).predict_labels_from_landmarks(window, fps=25)
    assert table.gesture_confidence.iloc[-1] == pytest.approx(expected[0], rel=1e-5)


def test_cross_validation(setup, tmp_path):
    trainer_class, config = setup
    summary = train_cv(trainer_class, config, tmp_path, use_wandb=False)
    folds = [json.loads((tmp_path / f"fold_{i}" / "results.json").read_text()) for i in (1, 2)]
    assert summary["mean_roc_auc"] == pytest.approx(np.mean([fold["roc_auc"] for fold in folds]))
    # windows: all, and the mock clips have an annotated time, so both scores are there
    assert summary["mean_balanced_accuracy"] == summary["mean_all_balanced_accuracy"]
    assert summary["mean_annotated_roc_auc"] != summary["mean_roc_auc"]
    # A score per corpus; ZHUBO is one person, so it is never validated
    for corpus in ("SAGA", "SAGAplus", "Multisimo", "Ecolang"):
        assert summary[f"corpus_{corpus}_n_folds"] >= 1
        assert 0 <= summary[f"mean_corpus_{corpus}_annotated_balanced_accuracy"] <= 1
    assert not any("ZHUBO" in key for key in summary)


def test_holdout(setup, tmp_path):
    trainer_class, config = setup
    results = train_holdout(trainer_class, config, tmp_path, use_wandb=False)
    assert 0 <= results["balanced_accuracy"] <= 1
    assert (tmp_path / WEIGHTS[trainer_class.model_name]).exists()


def test_windows_must_fit_in_the_clips(setup, tmp_path):
    trainer_class, config = setup
    config.data = replace(config.data, min_video_length=3)
    with pytest.raises(ValueError, match="min_video_length"):
        train_final(trainer_class, config, tmp_path, use_wandb=False)


def test_batches_use_every_corpus_and_label_equally():
    def clip(value):
        return np.full((30, 92), value)

    videos = {"NoGesture": [clip(1)] * 50 + [clip(2)], "Gesture": [clip(3), clip(4), clip(5)]}
    corpora = {"NoGesture": ["big"] * 50 + ["small"], "Gesture": ["big", "small", "one label"]}
    starts = {label: [np.arange(6)] * len(clips) for label, clips in videos.items()}
    windows, is_gesture = next(make_train_generator(videos, corpora, starts, batch_size=4000, window_length=25, seed=0))
    assert windows.shape == (4000, 25, 92)
    values = windows[:, 0, 0]
    np.testing.assert_array_equal(is_gesture[:, 0], values >= 3)
    for value in (1, 2, 3, 4):
        assert np.mean(values == value) == pytest.approx(0.25, abs=0.03)
    assert not (values == 5).any()


def test_threshold_and_roc_auc():
    metrics = evaluate_windows(np.array([False, False, True, True]), np.array([0.1, 0.6, 0.6, 0.9]), threshold=0.6)
    assert metrics["Gesture_accuracy"] == 1  # a probability at the threshold counts as Gesture
    assert metrics["NoGesture_accuracy"] == 0.5
    assert metrics["roc_auc"] == 0.875


def test_annotated_windows(setup, mock_file, tmp_path):
    """With windows: annotated, training and validation use only windows whose deciding frame is inside the annotated time."""
    trainer_class, config = setup
    config.data = replace(config.data, windows="annotated")
    trainer = trainer_class(config)
    dataset = load_structured_dataset(config.data, config.features.target_fps)
    clips = extract_all_videos(dataset, config.data.class_labels, config.data.min_video_length)
    window_length, deciding = config.features.window_length, trainer.deciding_frame()
    assert deciding == (window_length - 1 if trainer_class is LGBMTrainer else window_length // 2)

    if trainer_class is LGBMTrainer:
        features, y, inside = trainer._extract_features(clips)
        chosen, chosen_y = trainer._chosen_features(clips, "test")
        np.testing.assert_array_equal(chosen, features[np.concatenate(inside)])
        assert 0 < len(chosen_y) < len(y)
    else:
        for label, starts in trainer._train_starts(clips).items():
            for clip_starts, annotated in zip(starts, clips.annotated[label], strict=True):
                assert annotated[clip_starts + deciding].all()
                assert annotated.sum() - len(clip_starts) <= 2 * deciding  # only frames near the clip ends cannot decide

    summary = train_cv(trainer_class, config, tmp_path, use_wandb=False)  # runs with the chosen windows
    assert summary["mean_balanced_accuracy"] == summary["mean_annotated_balanced_accuracy"]
    assert summary["mean_all_roc_auc"] != summary["mean_roc_auc"]


def test_annotated_windows_need_the_annotated_time(setup, tmp_path):
    trainer_class, config = setup
    path = tmp_path / "without_times.npz"
    with np.load(config.data.npz_path, allow_pickle=True) as data:
        dataset = {key: data[key] for key in data.files}
    for key in ("Gesture_metadata", "NoGesture_metadata"):
        dataset[key] = np.array([{k: v for k, v in meta.items() if not k.startswith("annotated")} for meta in dataset[key]], dtype=object)
    np.savez(path, **dataset)
    config.data = replace(config.data, npz_path=str(path), windows="annotated")
    with pytest.raises(ValueError, match="--clips-info"):
        train_final(trainer_class, config, tmp_path / "model", use_wandb=False)


def test_exclude_corpora(setup, tmp_path):
    trainer_class, config = setup
    config.data = replace(config.data, exclude_corpora=("SAGA",))
    summary = train_cv(trainer_class, config, tmp_path, use_wandb=False)
    assert summary["corpus_SAGA_n_folds"] >= 1  # left out of training only, still validated
    config.data = replace(config.data, exclude_corpora=("Saga",))
    with pytest.raises(ValueError, match="unknown corpora"):
        train_cv(trainer_class, config, tmp_path, use_wandb=False)


def test_exclude_corpora_keeps_the_other_clips():
    clips = Clips({"Gesture": ["a", "b", "c"]}, {"Gesture": ["SAGA", "ZHUBO", "SAGA"]}, {"Gesture": [None, 1, None]})
    kept = exclude_corpora(clips, ("SAGA",), "test")
    assert kept == Clips({"Gesture": ["b"]}, {"Gesture": ["ZHUBO"]}, {"Gesture": [1]})
    assert exclude_corpora(clips, (), "test") is clips
    with pytest.raises(ValueError, match="no Gesture clips"):
        exclude_corpora(clips, ("SAGA", "ZHUBO"), "test")
