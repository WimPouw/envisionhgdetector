# envisionhgdetector/model_lightgbm.py
"""
LightGBM-based gesture detection model.
Updated for Config 13 (World landmarks, 100 features, 2-class).

Classes: NoGesture, Gesture (Move merged into NoGesture)
Features: 100 engineered features from 92 world landmarks
Window: 5 frames
"""

import warnings

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from collections import deque
from tqdm import tqdm
from envisionhgdetector.config_schema import LIGHTGBM_Config
from envisionhgdetector.state import Labels
from envisionhgdetector.utils import check_enough_frames, create_features_per_frame, create_predictions, get_prediction, get_video_fps
from .model_file import SavedModel, load_model
from ..model_template import ModelTemplate
from ...features.registry import get_feature_set
from ...features.windowing import get_frame_step
from ...mediapipe_processing import HolisticProcessor, extract_video_features

# The engineered features are computed from windows of these
LANDMARK_FRAMES = get_feature_set("world")

class LightGBMGestureModel(ModelTemplate):
    """
    LightGBM-based gesture detection model.
    Matches Config 13 training: 100 features from world landmarks.
    
    2-class model: NoGesture vs Gesture (Move merged into NoGesture)
    """
    
    def __init__(self, config: LIGHTGBM_Config):
        """Initialize LightGBM model with configuration."""
        self.config = config

        self.load_model(config.weights_path)

    def load_model(self, model_path: str | Path):
        """Load the model file and check that it matches the config."""
        print(f"Loading LightGBM model from {model_path}")
        
        try:
            saved = load_model(model_path)
            self._check_model_matches_config(saved)
            
            self.model = saved.model
            self.scaler = saved.scaler
            self.gesture_labels = saved.class_labels  # in the order of the model's output
            self.window_size = self.config.window_length
            self.n_features = self.config.feature_set.width
            
            # Update buffer size
            self.landmarks_buffer = deque(maxlen=self.window_size)
            
            print(f"✓ LightGBM model loaded successfully!")
            print(f"  Window size: {self.window_size} frames")
            print(f"  Features: {self.n_features}")
            print(f"  Classes (model order): {self.gesture_labels}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load LightGBM model from {model_path}: {str(e)}")
    
    def _check_model_matches_config(self, saved: SavedModel) -> None:
        """Raise an error if the model was trained with other features or classes than the config describes."""
        feature_set = self.config.feature_set
        checks = [
            ("number of features", saved.scaler.n_features_in_, feature_set.width),
            ("number of outputs", saved.model.num_model_per_iteration(), len(saved.class_labels)),
            ("class labels", sorted(saved.class_labels), sorted(self.config.gesture_labels)),
        ]
        # older files do not state these
        if saved.feature_set is not None:
            checks.append(("feature set", saved.feature_set, feature_set.name))
        if saved.feature_version is not None:
            checks.append((f"version of feature set {feature_set.name!r}", saved.feature_version, feature_set.version))
        if saved.window_length is not None:
            checks.append(("window length", saved.window_length, self.config.window_length))
        if saved.feature_version is not None:  # target_fps can be None in a file that states it
            checks.append(("target_fps", saved.target_fps, self.config.target_fps))
        for name, trained, expected in checks:
            if trained != expected:
                raise ValueError(f"{name}: the model was trained with {trained}, but the config or code has {expected}.")

        if saved.feature_version is None:
            warnings.warn(
                "This LightGBM model is in the old .pkl format, which does not state which version of the features "
                "it was trained with. The engineered features have changed since: they now use the mean of the window "
                "instead of its last frame. The predictions may be less accurate until the model is retrained.",
                UserWarning,
                stacklevel=2,
            )
        if saved.window_length is None:
            warnings.warn(
                "This LightGBM model does not state its window length, so window_length "
                f"{self.config.window_length} from the config could not be checked.",
                UserWarning,
                stacklevel=2,
            )

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Run inference on input features.
        
        Args:
            features: One row per window, shape (n_windows, n_features)
            
        Returns:
            Probabilities with shape (n_windows, n_classes), in the order of gesture_labels
        """
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError(f"Expected features of shape (n_windows, {self.n_features}), got {features.shape}.")
        return self.model.predict(self.scaler.transform(features))
    
    def extract_features_from_frame(self, frame: np.ndarray, processor: HolisticProcessor) -> Optional[np.ndarray]:
        """Like extract_features_from_landmarks, for a video frame (BGR). Used for realtime detection."""
        height, width = frame.shape[:2]
        landmarks = LANDMARK_FRAMES.extract(processor.process_frame(frame), width, height)
        return self.extract_features_from_landmarks(None if landmarks is None else np.array(landmarks, dtype=np.float32))

    def extract_features_from_landmarks(self, landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """
        Add the landmarks of one frame to the buffer and return the features of the latest window.
        
        Args:
            landmarks: The 92 world landmark values of one frame, or None if no person was found
            
        Returns:
            Array of shape (n_features,), or None if landmarks is None or the first window is not full yet
        """
        if landmarks is None:
            return None
        self.landmarks_buffer.append(landmarks)
        if len(self.landmarks_buffer) < self.window_size:
            return None
        return self.config.feature_set.extract_window(np.array(self.landmarks_buffer))
    
    def reset_buffer(self):
        """Clear the landmark buffer."""
        self.landmarks_buffer.clear()
    
    def _predict_frames(
        self, landmarks_per_frame: Sequence[Optional[np.ndarray]]
    ) -> Tuple[np.ndarray, List[int], List[str], np.ndarray]:
        """Predict every window of consecutive frames. The result belongs to the last frame of the window.

        Returns:
            The features of the windows, the position in landmarks_per_frame of the last frame of each
            window, and the label and gesture probability of each window
        """
        self.reset_buffer()
        features, positions = [], []
        for position, landmarks in enumerate(tqdm(landmarks_per_frame, desc="Computing features", unit="frame")):
            window_features = self.extract_features_from_landmarks(landmarks)
            if window_features is not None:
                features.append(window_features)
                positions.append(position)
        if not features:
            print(f"Only {len(self.landmarks_buffer)} frames show a person, {self.window_size} are needed for a prediction. No gestures detected.")
            return np.array([]), [], [], np.array([])

        features = np.array(features)
        probabilities = self.predict(features)[:, self.gesture_labels.index(Labels.GESTURE)]
        labels = [get_prediction(probability, self.config.thresholds.gesture_threshold) for probability in probabilities]
        return features.astype(float), positions, labels, probabilities  # the features file is float64

    def predict_video_from_landmarks(
        self,
        landmarks_per_frame: np.ndarray,
        fps: float,
        stride: int = 1,
    ) -> pd.DataFrame:
        """Predict from landmarks with one row per video frame. stride skips frames, on top of target_fps."""
        if stride < 1:
            raise ValueError("stride must be at least 1.")
        frame_step = get_frame_step(fps, self.config.target_fps) * stride
        sampled_landmarks = landmarks_per_frame[::frame_step]
        check_enough_frames(len(sampled_landmarks), self.window_size)

        _, positions, labels, probabilities = self._predict_frames(sampled_landmarks)
        frame_indices = [position * frame_step for position in positions]
        return create_predictions(len(landmarks_per_frame), fps, frame_step, frame_indices, labels, probabilities)

    def predict_video(
        self,
        video_path: str | Path,
        stride: int = 1,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Return the predictions and features, with one row per video frame. stride skips frames, on top of target_fps."""
        if stride < 1:
            raise ValueError("stride must be at least 1.")
        fps = get_video_fps(video_path)
        frame_step = get_frame_step(fps, self.config.target_fps) * stride
        landmarks_per_frame, _, frame_indices, n_frames, n_sampled_frames = extract_video_features(
            video_path,
            LANDMARK_FRAMES,
            frame_step=frame_step,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        print(f"Extracted landmarks of {len(landmarks_per_frame)} frames from video: {video_path} ({fps:.1f}fps, {n_frames} frames)")
        check_enough_frames(n_sampled_frames, self.window_size)

        features, positions, labels, probabilities = self._predict_frames(np.array(landmarks_per_frame, dtype=np.float32))
        result_frames = [frame_indices[position] for position in positions]
        predictions = create_predictions(n_frames, fps, frame_step, result_frames, labels, probabilities)
        return predictions, create_features_per_frame(features, result_frames, n_frames, self.n_features)
