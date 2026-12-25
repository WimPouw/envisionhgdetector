"""The command line. The webcam itself is not tested."""

import shutil
import sys

import pytest
from test_videos import video_folder  # noqa: F401 (video_folder is a fixture)

from envisionhgdetector import RealtimeGestureDetector, use_cli
from envisionhgdetector.utils import find_videos


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["envisionhgdetector", *map(str, arguments)])
    return use_cli.main()


def test_detect_and_postprocessing(video_folder, tmp_path, monkeypatch):  # noqa: F811
    videos, output = tmp_path / "videos", tmp_path / "output"
    (videos / "sub").mkdir(parents=True)
    shutil.copy(video_folder / "person.mp4", videos / "sub" / "kid.mp4")

    assert run(monkeypatch, "detect", videos, output, "--model", "combined", "--label-video", "--gesture-threshold", "0") == 0
    results = output / "videos" / "kid"
    assert (results / "inference" / "kid_segments.csv").exists()
    assert (results / "postprocessing" / "kid_labeled.mp4").exists()

    assert run(monkeypatch, "postprocessing", videos, output) == 0
    assert (output / "analysis" / "dtw_distances.npy").exists()
    assert list((results / "postprocessing" / "segments").rglob("*_cnn_features.npy"))


def test_elan_only_and_failed_videos(video_folder, tmp_path, monkeypatch):  # noqa: F811
    assert run(monkeypatch, "detect", video_folder, tmp_path, "--model", "lightgbm", "--elan-only") == 1  # one is broken
    assert {path.suffix for path in (tmp_path / "videos").rglob("*") if path.is_file()} == {".eaf"}


@pytest.mark.parametrize("arguments", [
    [], ["detect"], ["detect", "missing.mp4"], ["postprocessing", "missing.mp4"],
    ["detect", ".", "--gesture-threshold", "1.5"], ["detect", ".", "--min-gap", "-1"],
    ["detect", ".", "--model", "combined", "--weights", "x.h5"], ["detect", ".", "--elan-only", "--label-video"],
])
def test_wrong_arguments(monkeypatch, arguments):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, *arguments)
    assert error.value.code == 2


def test_webcam_options(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(RealtimeGestureDetector, "process_webcam", lambda self, **options: calls.append(options))
    run(monkeypatch, "webcam", "--duration", "3", "--camera-index", "1", "--no-display", "--no-save-video",
        "--no-create-gesture-segments", "--output-folder", tmp_path)
    assert calls == [{
        "duration": 3, "camera_index": 1, "show_display": False, "save_video": False,
        "create_gesture_segments": False, "output_folder": tmp_path,
    }]
    assert run(monkeypatch, "webcam", "--test") == 0
    with pytest.raises(FileNotFoundError):
        run(monkeypatch, "webcam", "--analyze", "--output-folder", tmp_path)
    (tmp_path / "session_20260101_000000").mkdir()
    assert run(monkeypatch, "webcam", "--analyze", "--output-folder", tmp_path) == 0


def test_find_videos_skips_own_results(tmp_path):
    for name in ("a.mp4", "sub/b.mp4", "._c.mp4", "videos/a/postprocessing/a_labeled.mp4", "videos/d.mp4"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert [path.name for path in find_videos(tmp_path, tmp_path, "*.mp4")] == ["a.mp4", "b.mp4", "d.mp4"]
