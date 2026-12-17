"""Choosing the frames of a video, and cutting them into windows."""

from typing import List, Optional

import numpy as np


def check_target_fps(target_fps: Optional[float]) -> None:
    """Raise if target_fps is not a positive number or None."""
    if target_fps is None:
        return
    if isinstance(target_fps, bool) or not isinstance(target_fps, (int, float)) or not 0 < target_fps < float("inf"):
        raise ValueError(f"target_fps must be a positive number, or null to use every frame, got {target_fps!r}.")


def get_frame_step(fps: float, target_fps: Optional[float]) -> int:
    """Return the step between the frames a model uses, so that it sees about target_fps frames per second.

    Only whole frames are skipped, so the rate is not exact: with target_fps 25, a video of 50 fps
    uses every second frame, and a video of 30 fps uses every frame. Slower videos are not changed.
    """
    if not fps > 0:
        raise ValueError(f"fps must be greater than zero, got {fps}.")
    if target_fps is None:
        return 1
    return max(1, round(fps / target_fps))


def create_windows(features: List[List[float]], window_length: int, stride: int) -> np.ndarray:
    """Return the windows as an array of shape (n_windows, window_length, n_features).

    stride is the step between windows. The array is empty if there are fewer frames than window_length.
    """
    if len(features) < window_length:
        return np.array([])
    return np.array([
        features[start:start + window_length]
        for start in range(0, len(features) - window_length + 1, stride)
    ])
