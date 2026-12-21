# envisionhgdetector/envisionhgdetector/model.py
"""
Gesture detection CNN model.
Architecture matches best performing config from hyperparameter search.

Best model: World landmarks (92 features) with residual CNN blocks.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple

from envisionhgdetector.utils import check_enough_frames, create_features_per_frame, create_predictions, get_prediction, get_video_fps
from envisionhgdetector.config_schema import CNN_B_Config
from envisionhgdetector.state import Labels
from .cnn_utils import build_cnn
from ..model_template import ModelTemplate
from ...features.windowing import create_windows, get_frame_step
from ...mediapipe_processing import extract_video_features

class CNNGestureModel(ModelTemplate):
    """
    Wrapper class for the gesture detection model.
    Handles model loading and inference.
    """
    def __init__(self, config: CNN_B_Config):
        """
        Initialize the model.
        
        Args:
            config: CNN_B_Config
        """
        self.config = config
        self.model = build_cnn(config.window_length, config.feature_set.width, config.model)
        self.load_weights(config.weights_path)

    def load_weights(self, weights_path: Path) -> None:
        """Load trained weights into the model."""
        try:
            self.model.load_weights(weights_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CNN weights from {weights_path}: {e}. The weights must be trained with the model and "
                f"features sections of the config (feature set {self.config.feature_set.name!r}, "
                f"preprocessing {self.config.model.preprocessing!r})."
            ) from e
        print(f"✓ Loaded weights from {weights_path}")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Run inference on input features.
        
        Args:
            features: Input features of shape (batch_size, window_length, n_features)
            
        Returns:
            Model predictions of shape (batch_size, 1), containing
            Gesture probabilities.
        """
        return self.model.predict(features, verbose=0)
    
    def _predict_frames(self, features: List[List[float]], stride: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return the label and the gesture probability of every row of features.

        The label is the majority vote of the windows that contain the frame, and the probability is
        their mean. So the two can disagree if some windows are above the threshold and some below.
        A frame in no window (only possible if stride > 1) has the probability NaN.
        """
        if stride < 1:
            raise ValueError("stride must be at least 1.")
        windows = create_windows(features, self.config.window_length, stride)
        window_probabilities = self.model.predict(windows).reshape(-1).astype(float)

        n_windows = np.zeros(len(features))
        gesture_votes = np.zeros(len(features))
        probability_sums = np.zeros(len(features))
        for window_index, probability in enumerate(window_probabilities):
            start = window_index * stride
            frames = slice(start, start + self.config.window_length)
            n_windows[frames] += 1
            probability_sums[frames] += probability
            if get_prediction(probability, self.config.thresholds.gesture_threshold) == Labels.GESTURE:
                gesture_votes[frames] += 1

        labels = np.where(gesture_votes > n_windows / 2, Labels.GESTURE, Labels.NOGESTURE)  # a tie is NoGesture
        probabilities = np.full(len(features), np.nan)
        np.divide(probability_sums, n_windows, out=probabilities, where=n_windows > 0)
        return labels, probabilities

    def predict_video_from_landmarks(self, landmarks_per_frame: np.ndarray, fps: float, stride: int = 1) -> pd.DataFrame:
        """Predict from landmarks with one row per video frame. stride is the step between windows."""
        n_frames = len(landmarks_per_frame)
        frame_step = get_frame_step(fps, self.config.target_fps)
        used_landmarks = landmarks_per_frame[::frame_step]
        check_enough_frames(len(used_landmarks), self.config.window_length)
        features = self.config.feature_set.from_world(used_landmarks)
        labels, probabilities = self._predict_frames(features, stride)
        return create_predictions(n_frames, fps, frame_step, range(0, n_frames, frame_step), labels, probabilities)

    def predict_video(
        self,
        video_path: str | Path,
        stride: int = 1
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Return the predictions and features, with one row per video frame. stride is the step between windows."""
        fps = get_video_fps(video_path)
        frame_step = get_frame_step(fps, self.config.target_fps)
        features, _, frame_indices, n_frames, n_sampled_frames = extract_video_features(
            video_path,
            self.config.feature_set,
            frame_step=frame_step,
            min_detection_confidence=self.config.thresholds.mediapipe_min_detection_confidence,
            min_tracking_confidence=self.config.thresholds.mediapipe_min_tracking_confidence,
        )
        print(f"Extracted {len(features)} feature frames from video: {video_path}")
        check_enough_frames(n_sampled_frames, self.config.window_length)

        if len(features) < self.config.window_length:
            print(f"Only {len(features)} frames show a person, {self.config.window_length} are needed for a prediction. No gestures detected.")
            predictions = create_predictions(n_frames, fps, frame_step, [], [], [])
        else:
            labels, probabilities = self._predict_frames(features, stride)
            predictions = create_predictions(n_frames, fps, frame_step, frame_indices, labels, probabilities)
        return predictions, create_features_per_frame(features, frame_indices, n_frames, self.config.feature_set.width)
