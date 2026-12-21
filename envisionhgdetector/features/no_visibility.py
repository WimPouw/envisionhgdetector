"""Feature sets without the visibility scores, to test if the models need them."""

from typing import List, Optional

import numpy as np

from .engineered import ENGINEERED_FEATURE_NAMES, extract_engineered
from .frame_features import extract_world
from .landmarks import WORLD_FEATURE_NAMES

# Positions of the values that are not visibility scores
_WORLD_COLUMNS = [i for i, name in enumerate(WORLD_FEATURE_NAMES) if not name.endswith("_visibility")]
_ENGINEERED_COLUMNS = [i for i, name in enumerate(ENGINEERED_FEATURE_NAMES) if not name.startswith("vis_")]

WORLD_NO_VISIBILITY_NAMES = [WORLD_FEATURE_NAMES[i] for i in _WORLD_COLUMNS]
ENGINEERED_NO_VISIBILITY_NAMES = [ENGINEERED_FEATURE_NAMES[i] for i in _ENGINEERED_COLUMNS]

WINDOW_LENGTH = 5  # the number of values of world_window_no_visibility depends on it
WORLD_WINDOW_NO_VISIBILITY_NAMES = [
    f"frame{frame}_{name}" for frame in range(WINDOW_LENGTH) for name in WORLD_NO_VISIBILITY_NAMES
]


def remove_visibility(world: np.ndarray) -> np.ndarray:
    """Turn world values of shape (n_frames, 92) into (n_frames, 69)."""
    return np.asarray(world)[:, _WORLD_COLUMNS]


def extract_world_no_visibility(results, width: int, height: int) -> Optional[List[float]]:
    """Return x, y and z of 23 landmarks: 69 values for one frame."""
    world = extract_world(results, width, height)
    return None if world is None else [world[i] for i in _WORLD_COLUMNS]


def extract_engineered_no_visibility(video: np.ndarray, window_length: int, stride: int) -> np.ndarray:
    """Return the engineered features without the 20 visibility features: 80 values per window."""
    return extract_engineered(video, window_length, stride)[:, _ENGINEERED_COLUMNS]


def extract_world_window_no_visibility(video: np.ndarray, window_length: int, stride: int) -> np.ndarray:
    """Return x, y and z of 23 landmarks in all 5 frames, one frame after the other: 345 values per window."""
    if window_length != WINDOW_LENGTH:
        raise ValueError(f"world_window_no_visibility needs window_length {WINDOW_LENGTH}, got {window_length}.")
    world = remove_visibility(video).astype(np.float32)
    starts = np.arange(0, len(world) - window_length + 1, stride)
    return world[starts[:, None] + np.arange(window_length)].reshape(len(starts), len(WORLD_WINDOW_NO_VISIBILITY_NAMES))
