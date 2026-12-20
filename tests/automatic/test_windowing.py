"""Which frames a model uses, and how they are cut into windows."""

import numpy as np
import pytest

from envisionhgdetector.features.windowing import create_windows, get_frame_step


@pytest.mark.parametrize("fps, target_fps, step", [
    (25, 25, 1),
    (29.97, 25, 1),
    (50, 25, 2),
    (59.94, 25, 2),
    (120, 25, 5),
    (10, 25, 1),  # slower than the target: every frame
    (120, None, 1),  # no target: every frame
])
def test_frame_step(fps, target_fps, step):
    assert get_frame_step(fps, target_fps) == step


@pytest.mark.parametrize("fps", [0, -25, float("nan")])
def test_frame_step_needs_a_valid_fps(fps):
    with pytest.raises(ValueError, match="fps"):
        get_frame_step(fps, 25)


def test_windows():
    frames = np.arange(6).reshape(6, 1)
    assert create_windows(frames, 4, stride=1)[:, :, 0].tolist() == [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]
    assert create_windows(frames, 4, stride=2)[:, :, 0].tolist() == [[0, 1, 2, 3], [2, 3, 4, 5]]
    assert len(create_windows(frames, 7, stride=1)) == 0
