"""Processing a folder of videos, with normal, empty, too short and broken files."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from envisionhgdetector.state import VALID_MODEL_NAMES

SAMPLE_VIDEO = Path(__file__).parents[1] / "sample_videos" / "ted-kid.mp4"
N_FRAMES = 30


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


@pytest.fixture(scope="module")
def video_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("videos")
    capture = cv2.VideoCapture(str(SAMPLE_VIDEO))
    person = [capture.read()[1] for _ in range(N_FRAMES)]
    capture.release()
    grey = np.full((240, 320, 3), 90, dtype=np.uint8)

    write_video(folder / "person.mp4", person)
    write_video(folder / "no_person.mp4", [grey] * N_FRAMES)
    write_video(folder / "short.mp4", [grey] * 3)
    (folder / "broken.mp4").write_bytes(b"not a video")
    (folder / "._hidden.mp4").write_bytes(b"made by macOS")
    return folder


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_process_folder(detectors, video_folder, tmp_path, name):
    results = detectors[name].process_folder(video_folder, tmp_path)

    # A failed video does not stop the others, and hidden files are skipped
    assert set(results) == {"person", "no_person", "short", "broken"}
    assert results["person"]["error"] is None
    assert results["no_person"]["error"] is None
    assert "Too short" in results["short"]["error"]
    assert "Could not open video" in results["broken"]["error"]
    assert results["broken"]["output_path"] is None

    log_file, = tmp_path.glob("*.log")
    log = log_file.read_text()
    assert log.count("| INFO |") == 2
    assert log.count("| ERROR |") == 2

    for video, found_person in (("person", True), ("no_person", False)):
        inference = tmp_path / "videos" / video / "inference"
        predictions = pd.read_csv(inference / f"{video}_predictions.csv")
        assert len(predictions) == N_FRAMES
        assert predictions.prediction_available.any() == found_person
        has_features = ~np.isnan(np.load(inference / f"{video}_features.npy")).all(axis=1)
        assert has_features.tolist() == predictions.prediction_available.tolist()
        assert (inference / f"{video}_segments.csv").exists()
        assert results[video]["output_path"].exists()
    assert set(predictions.prediction) == {"NoGesture"}  # the video without a person


@pytest.mark.parametrize("name", VALID_MODEL_NAMES)
def test_missing_files_raise(detectors, tmp_path, name):
    with pytest.raises(FileNotFoundError):
        detectors[name].process_video(tmp_path / "missing.mp4", tmp_path)
    with pytest.raises(FileNotFoundError):
        detectors[name].process_folder(tmp_path / "missing", tmp_path)
