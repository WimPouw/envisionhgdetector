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

from envisionhgdetector.utils import get_prediction, create_segments, get_video_fps 
from envisionhgdetector.config_schema import CNN_B_Config
from envisionhgdetector.state import PredictionColumns, Row, Labels, ModelNames
from .cnn_utils import build_cnn
from .preprocessing import VideoProcessor
from ..model_template import ModelTemplate
from ...features.windowing import create_windows

class GestureModel(ModelTemplate):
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
        print('THIS IS NEW CNN B CODE')
        self.config = config
        self.video_processor = VideoProcessor(feature_set=config.feature_set)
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
        windows = create_windows(features, self.config.window_length, stride)
        if len(windows) == 0:
            return pd.DataFrame()

        window_predictions = self.model.predict(windows).reshape(-1)

        frame_votes = [[] for _ in range(len(features))]
        frame_probability_sums = np.zeros(len(features), dtype=float)
        frame_vote_counts = np.zeros(len(features), dtype=np.int64)

        for window_index, gesture_probability in enumerate(window_predictions):
            start = window_index * stride
            end = start + self.config.window_length
            gesture_probability = float(gesture_probability)
            no_gesture_probability = 1 - gesture_probability
            move_probability = 0.0  # CNN-B does not predict move probability

            label = get_prediction(
                no_gesture_probability,
                gesture_probability,
                move_probability,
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
                move_confidence = 0.0,  # CNN-B does not predict move confidence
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
        features, timestamps, frame_indices = self.video_processor.process_video(video_path)
        print(f"Extracted {len(features)} feature frames from video: {video_path}")

        if not features:
            return pd.DataFrame(), {"error": "No features detected"}, pd.DataFrame(), np.array([]), []

        fps = get_video_fps(video_path)
        results_df = self.predict_video_from_landmarks(features, fps, stride)
        if not results_df.empty:
            if len(timestamps) < len(results_df):
                raise ValueError(
                    "Video processor returned fewer timestamps than feature frames."
                )
            results_df[PredictionColumns.TIMESTAMP] = np.asarray(timestamps[:len(results_df)])

        print("Creating Segments")
        try:
            segments = create_segments(
                results_df,
                min_gap_s=self.config.thresholds.min_gap_s,
                min_length_s=self.config.thresholds.min_length_s
            )
        except Exception as e:
            print(f"Error creating segments: {e}")
            segments = pd.DataFrame()

        print(f"Created {len(segments)} segments from predictions.")

        print('Creating Statistics')
        stats = {
            'average_gesture': float(results_df[PredictionColumns.GESTURE_CONFIDENCE].mean()),
            'model_type': ModelNames.CNN_B,
        }

        return results_df, stats, segments, features, timestamps
