"""The scripts in training/: train.py, build_dataset.py and get_best_config.py. Nothing is sent to W&B."""

import json
import sys

import numpy as np
import pytest
import train
from build_dataset import build_dataset
from envision_training.data import CORPORA, load_structured_dataset
from generate_mock_data import generate_mock_dataset
from get_best_config import save_config

from envisionhgdetector.config_schema import DataConfig
from envisionhgdetector.state import VALID_MODEL_NAMES


def load_default(name):
    return train.load_config(name, train.CONFIGS_DIR / f"{name}.yaml", npz_path=None, quick=False)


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
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model", name, "--mode", "cv", "--quick", "--no-wandb",
        "--npz-path", str(tmp_path / "mock.npz"), "--output-dir", str(tmp_path / "results"),
    ])
    train.main()
    assert "mean_balanced_accuracy" in json.loads((tmp_path / "results" / "results.json").read_text())


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_config_of_the_best_run(name, tmp_path):
    config = load_default(name)
    config.apply_sweep_values({"model": {"learning_rate": 0.5}} if name == "lightgbm" else {"model": {"dense_units": 7}})
    save_config(name, train.describe_run(config), "entity/project/run", tmp_path / "best.yaml")
    best = train.load_config(name, tmp_path / "best.yaml", npz_path=None, quick=False)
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
    config = DataConfig(npz_path=str(path), class_labels=("NoGesture", "Gesture"), min_video_length=25, windows="all", exclude_corpora=())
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


def test_build_dataset_with_clips_info(clips_folder, tmp_path):
    """V0 has the current clips info format, V1 the older one without padded_start."""
    info = clips_folder / "ClipsInfo"  # next to the label folders, as in the split folder of the pipeline
    info.mkdir()
    for video, clip in (
        ("V0", {"start": 10.2, "end": 10.4, "padded_start": 9.8, "padded_end": 10.8, "video_duration": 60.0}),
        ("V1", {"start": 0.3, "end": 0.5}),
    ):
        entries = [{"id": 0, "label": label, "type": "x", **clip} for label in ("Gesture", "NoGesture")]
        (info / f"SAGA_{video}_clips_info.json").write_text(json.dumps(entries))

    with pytest.raises(ValueError, match="ClipsInfo"):  # without --clips-info it is an unknown label folder
        build_dataset(clips_folder, tmp_path / "c.npz", n_workers=2)
    with pytest.raises(ValueError, match="--padding"):
        build_dataset(clips_folder, tmp_path / "a.npz", n_workers=2, clips_info=info)
    path = tmp_path / "dataset.npz"
    build_dataset(clips_folder, path, n_workers=2, clips_info=info, padding=0.4)
    with np.load(path, allow_pickle=True) as data:
        for label in ("Gesture", "NoGesture"):
            times = [(meta["annotated_start"], meta["annotated_end"]) for meta in data[f"{label}_metadata"]]
            assert times == [pytest.approx((0.4, 0.6)), pytest.approx((0.3, 0.5))]  # V1: the video starts 0.3 s before the gesture
            assert [meta["padding_estimated"] for meta in data[f"{label}_metadata"]] == [False, True]

    (info / "SAGA_V1_clips_info.json").unlink()
    with pytest.raises(ValueError, match="not in the clips info"):
        build_dataset(clips_folder, tmp_path / "b.npz", n_workers=2, clips_info=info, padding=0.4)


@pytest.mark.parametrize("name", ["lightgbm", "cnn_b"])
def test_compare_windows_config(name):
    config = train.load_config(name, train.CONFIGS_DIR / f"compare_windows_{name}.yaml", npz_path=None, quick=False)
    assert config.sweep["parameters"]["data"]["parameters"]["windows"]["values"] == ["all", "annotated"]
    for windows in ("all", "annotated"):
        config.apply_sweep_values({"data": {"windows": windows}})
        assert config.data.windows == windows


def test_compare_corpora_config():
    config = train.load_config("lightgbm", train.CONFIGS_DIR / "compare_corpora_lightgbm.yaml", npz_path=None, quick=False)
    values = config.sweep["parameters"]["data"]["parameters"]["exclude_corpora"]["values"]
    assert values[0] == [] and sorted(corpus for value in values[1:] for corpus in value) == sorted(CORPORA)
    config.apply_sweep_values({"data": {"exclude_corpora": ["SAGA"]}})  # W&B gives a list
    assert config.data.exclude_corpora == ("SAGA",)
