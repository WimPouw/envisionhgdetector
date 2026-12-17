# envisionhgdetector/envisionhgdetector/model.py
"""
Gesture detection CNN model.
Architecture matches best performing config from hyperparameter search.

Best model: World landmarks (92 features) with residual CNN blocks.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List

from envisionhgdetector.utils import check_enough_frames, create_segments, empty_predictions, get_prediction, get_video_fps
from envisionhgdetector.config_schema import CNN_B_Config
from envisionhgdetector.state import PredictionColumns, Row, Labels, ModelNames
from .cnn_utils import build_cnn
from ..model_template import ModelTemplate
from ...features.windowing import create_windows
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
    
    def predict_video_from_landmarks(self, features: np.ndarray, fps:float, stride: int = 1) -> pd.DataFrame:
        # TODO
        '''
        Behaviorally, this is per-feature-frame majority voting, not per-original-video-frame prediction. Frames that are not represented in features cannot be recovered by this method alone.
        '''
        """Predict one binary label for every extracted feature frame."""
        check_enough_frames(len(features), self.config.window_length)
        windows = create_windows(features, self.config.window_length, stride)

        window_predictions = self.model.predict(windows).reshape(-1)

        frame_votes = [[] for _ in range(len(features))]
        frame_probability_sums = np.zeros(len(features), dtype=float)
        frame_vote_counts = np.zeros(len(features), dtype=np.int64)

        for window_index, gesture_probability in enumerate(window_predictions):
            start = window_index * stride
            end = start + self.config.window_length
            gesture_probability = float(gesture_probability)
            no_gesture_probability = 1 - gesture_probability

            label = get_prediction(
                no_gesture_probability,
                gesture_probability,
                self.config.thresholds.motion_threshold,
                self.config.thresholds.gesture_threshold
            )

            for frame_index in range(start, min(end, len(features))):
                frame_votes[frame_index].append(label)
                frame_probability_sums[frame_index] += gesture_probability
                frame_vote_counts[frame_index] += 1

        frame_probabilities = np.zeros(len(features), dtype=float)
        valid_frames = frame_vote_counts > 0
        frame_probabilities[valid_frames] = (
            frame_probability_sums[valid_frames] / frame_vote_counts[valid_frames]
        )

        frame_predictions = []
        for votes in frame_votes:
            if not votes:
                frame_predictions.append(Labels.NOGESTURE)  # Default to NoGesture if no votes
                continue

            gesture_votes = votes.count(Labels.GESTURE)
            no_gesture_votes = votes.count(Labels.NOGESTURE)
            frame_predictions.append(
                Labels.GESTURE if gesture_votes > no_gesture_votes else Labels.NOGESTURE
            )

        all_predictions = []
        for frame_idx, prediction in enumerate(frame_predictions):
            all_predictions.append(Row(
                frame_index=frame_idx,
                prediction=prediction,
                confidence=frame_probabilities[frame_idx],
                gesture_confidence= frame_probabilities[frame_idx],
                motion_confidence= frame_probabilities[frame_idx],
                no_gesture_confidence=1.0 - frame_probabilities[frame_idx],
                timestamp=frame_idx / fps,
            ))

        results = pd.DataFrame([vars(row) for row in all_predictions])

        return results

    def predict_video(
        self,
        video_path: str | Path,
        stride: int = 1
    ) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame, np.ndarray, List[float]]:
        """Predict video labels with the binary CNN-B model."""
        # TODO
        '''
        One additional issue: results_df currently uses frame_index, while the video path also has frame_indices. They are not necessarily the same thing. Later, you should map the feature-frame indices back to frame_indices before treating them as original video-frame indices.
        '''
        fps = get_video_fps(video_path)
        features, timestamps, _, n_frames, n_sampled_frames = extract_video_features(
            video_path,
            self.config.feature_set,
            frame_step=max(1, round(fps / 25)),  # about 25 frames per second
            min_detection_confidence=self.config.thresholds.mediapipe_min_detection_confidence,
            min_tracking_confidence=self.config.thresholds.mediapipe_min_tracking_confidence,
        )
        print(f"Extracted {len(features)} feature frames from video: {video_path}")
        check_enough_frames(n_sampled_frames, self.config.window_length)

        if len(features) < self.config.window_length:
            print(f"Only {len(features)} frames show a person, {self.config.window_length} are needed for a prediction. No gestures detected.")
            results_df = empty_predictions(n_frames, fps)
        else:
            results_df = self.predict_video_from_landmarks(features, fps, stride)
            results_df[PredictionColumns.TIMESTAMP] = np.asarray(timestamps)

        print("Creating Segments")
        segments = create_segments(
            results_df,
            min_gap_s=self.config.thresholds.min_gap_s,
            min_length_s=self.config.thresholds.min_length_s
        )

        print(f"Created {len(segments)} segments from predictions.")

        print('Creating Statistics')
        stats = {
            'average_gesture': float(results_df[PredictionColumns.GESTURE_CONFIDENCE].mean()),
            'model_type': ModelNames.CNN_B,
        }

        return results_df, stats, segments, features, timestamps
