"""Interface template for a gesture model used by the detector layer.

All models inherit from it. How a model gets its features from a video is still specific
to each model.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ModelTemplate(ABC):
    """Common inference interface for video and landmark inputs."""

    @abstractmethod
    def __init__(self, config: Any) -> None:
        """Store configuration and load the model resources needed for inference."""

    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return raw model scores for a batch of model-ready features.

        The feature shape and score columns depend on the model. Callers should
        use the normalized ``predict_video_from_landmarks`` output when they
        need labels or cross-model confidence columns.
        """

    @abstractmethod
    def predict_video_from_landmarks(
        self, landmarks_per_frame: np.ndarray, fps: float, stride: int = 1
    ) -> pd.DataFrame:
        """Return predictions from pre-extracted landmarks, as made by ``utils.create_predictions``.

        ``fps`` is the frame rate of the video. ``stride`` is the step between windows (CNN) or
        between the frames that are used (LightGBM).
        Raise an error if there are fewer frames than the model needs.
        """

    @abstractmethod
    def predict_video(
        self, video_path: str | Path, stride: int = 1
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Return the predictions of a video and the features of the model.

        The predictions are made by ``utils.create_predictions``, so all models give the same columns
        and one row per video frame. The detector makes the segments and statistics from them.
        The features are made by ``utils.create_features_per_frame``, also with one row per video frame.

        Raise an error if the video cannot be read or is too short. A video without
        enough frames that show a person is a normal result: every frame is NoGesture.
        """
