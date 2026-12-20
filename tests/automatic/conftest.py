"""Fixtures shared by the automatic tests. Run them with `pytest` from the repository folder."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must be set before TensorFlow is imported: the tests run on the CPU
os.environ["OMP_NUM_THREADS"] = "4"  # LightGBM would use all cores, which is slow on a busy computer

import numpy as np
import pytest

from envisionhgdetector import GestureDetector
from envisionhgdetector.state import VALID_MODEL_NAMES


@pytest.fixture(scope="session")
def detectors():
    """The shipped models with default thresholds, by model name."""
    return {name: GestureDetector(name) for name in VALID_MODEL_NAMES}


@pytest.fixture
def landmarks():
    """Made-up landmark frames that change slowly: 60 frames with 92 values."""
    steps = np.random.default_rng(0).normal(0, 0.02, (60, 92))
    return np.cumsum(steps, axis=0).astype(np.float32)
