"""Cutting a sequence into windows."""

from typing import List

import numpy as np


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
