"""The scripts in training/: train.py, build_dataset.py and get_best_config.py. Nothing is sent to W&B."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest
import train
from build_dataset import build_dataset
from envision_training.data import load_structured_dataset
from generate_mock_data import generate_mock_dataset
from get_best_config import save_config

from envisionhgdetector.config_schema import DataConfig
from envisionhgdetector.state import VALID_MODEL_NAMES


def load_default(name):
    return train.load_config(name, train.CONFIGS_DIR / f"{name}.yaml", quick=False)


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_sweep_parameters_are_settings(name):
    """apply_sweep_values raises an error for a name that does not exist."""
    config = load_default(name)
    values = {
        section: {key: space["values"][0] if "values" in space else space["max"] for key, space in content["parameters"].items()}
        for section, content in config.sweep["parameters"].items()
    }
    config.apply_sweep_values(values)
    assert config.to_dict()["model"].items() >= values["model"].items()


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_train_script(name, tmp_path, monkeypatch):
    generate_mock_dataset(tmp_path / "mock.npz")
    config = load_default(name)
    config.data = replace(config.data, npz_path=str(tmp_path / "mock.npz"))
    config.to_yaml(tmp_path / "config.yaml")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model", name, "--mode", "cv", "--quick", "--no-wandb",
        "--config", str(tmp_path / "config.yaml"), "--output-dir", str(tmp_path / "results"),
    ])
    train.main()
    assert "mean_balanced_accuracy" in json.loads((tmp_path / "results" / "results.json").read_text())


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_config_of_the_best_run(name, tmp_path):
    config = load_default(name)
    config.apply_sweep_values({"model": {"learning_rate": 0.5}} if name == "lightgbm" else {"model": {"dense_units": 7}})
    save_config(name, train.describe_run(config), "entity/project/run", tmp_path / "best.yaml")
    best = train.load_config(name, tmp_path / "best.yaml", quick=False)
    assert best.to_dict() == config.to_dict()
    assert best.provenance["wandb_run"] == "entity/project/run"
    with pytest.raises(ValueError, match="no settings"):
        save_config(name, {"model/dense_units": 7}, "entity/project/old_run", tmp_path / "old.yaml")


@pytest.fixture
def clips_folder(tmp_path):
    """One npz file per clip, as made from the clips of corpus_creation_pipeline."""
    for label in ("Gesture", "NoGesture"):
        (tmp_path / "clips" / label).mkdir(parents=True)
        for i in range(2):
            np.savez(
                tmp_path / "clips" / label / f"SAGA_V{i}_0_{label}_x.npz",
                world_body_landmarks=np.full((30, 33, 4), i, dtype=np.float32), video_name=f"V{i}", corpus="SAGA",
                speaker=f"V{i}", clip_id="0", category=label, subtype="x", fps=29.97, frame_width=640, frame_height=480,
            )
    return tmp_path / "clips"


def test_build_dataset(clips_folder, tmp_path):
    path = tmp_path / "dataset.npz"
    build_dataset(clips_folder, path, n_workers=2)
    config = DataConfig(npz_path=str(path), class_labels=("NoGesture", "Gesture"), min_video_length=25)
    dataset = load_structured_dataset(config, target_fps=25)
    for label in config.class_labels:
        assert [clip.shape for clip in dataset[f"{label}_landmarks"]] == [(30, 92)] * 2
        assert [clip[0, 0] for clip in dataset[f"{label}_landmarks"]] == [0, 1]
        assert [(meta["speaker"], meta["fps"]) for meta in dataset[f"{label}_metadata"]] == [("V0", 29.97), ("V1", 29.97)]
    with pytest.raises(FileExistsError):
        build_dataset(clips_folder, path, n_workers=2)


def test_build_dataset_errors(clips_folder, tmp_path):
    (clips_folder / "Gesture" / "broken.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="broken.npz"):
        build_dataset(clips_folder, tmp_path / "a.npz", n_workers=2)
    (clips_folder / "Move").mkdir()
    with pytest.raises(ValueError, match="Move"):
        build_dataset(clips_folder, tmp_path / "b.npz", n_workers=2)
