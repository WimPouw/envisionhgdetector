# envisionhgdetector/model_lightgbm.py
"""
LightGBM-based gesture detection model.
Updated for Config 13 (World landmarks, 100 features, 2-class).

Classes: NoGesture, Gesture (Move merged into NoGesture)
Features: 100 engineered features from 92 world landmarks
Window: 5 frames
"""

import warnings

import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
from tqdm import tqdm
from envisionhgdetector.config_schema import LIGHTGBM_Config
from envisionhgdetector.state import Row, Labels, ModelNames, PredictionColumns
from envisionhgdetector.utils import get_prediction, create_segments, open_video
from .lightgbm_utils import expand_predictions_to_frames
from .model_file import SavedModel, load_model
from ..model_template import ModelTemplate
from ...features.frame_features import extract_world
from ...mediapipe_processing import HolisticProcessor

class LightGBMGestureModel(ModelTemplate):
    """
    LightGBM-based gesture detection model.
    Matches Config 13 training: 100 features from world landmarks.
    
    2-class model: NoGesture vs Gesture (Move merged into NoGesture)
    """
    
    def __init__(self, config: LIGHTGBM_Config):
        """Initialize LightGBM model with configuration."""
        print('THIS IS NEW LIGHTGBM CODE')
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

    def extract_world_landmarks(
        self,
        frame: np.ndarray,
        model_complexity: int = 1,
        processor: Optional[HolisticProcessor] = None,
    ) -> Optional[np.ndarray]:
        """
        Extract world landmarks from frame using MediaPipe Holistic.
        
        Returns:
            Array of 92 features (23 landmarks × 4: x, y, z, visibility)
            or None if pose not detected
        """
        if processor is None:
            with HolisticProcessor(
                static_image_mode=False,
                model_complexity=model_complexity,
                enable_segmentation=False,
                smooth_landmarks=True,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            ) as processor:
                return self.extract_world_landmarks(frame, model_complexity, processor)

        results = processor.process_frame(frame, readonly=True)
        
        height, width = frame.shape[:2]
        features = extract_world(results, width, height)
        if features is None:
            return None
        return np.array(features, dtype=np.float32)
    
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
    
    def extract_features_from_frame(
        self, frame: np.ndarray, processor: Optional[HolisticProcessor] = None
    ) -> Optional[np.ndarray]:
        """Like extract_features_from_landmarks, for a video frame (BGR)."""
        return self.extract_features_from_landmarks(self.extract_world_landmarks(frame, processor=processor))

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
    
    def predict_video_from_landmarks(
        self,
        landmarks_per_frame: np.ndarray,
        fps: float,
        stride: int = 1,
    ) -> pd.DataFrame:
        """LightGBM prediction from landmarks method with CNN-compatible output."""
        if fps <= 0:
            raise ValueError("fps must be greater than zero.")
        if stride < 1:
            raise ValueError("stride must be at least 1.")

        self.reset_buffer()
        
        predictions = []
        sampled_landmarks = landmarks_per_frame[::stride]
        usable_frames = sum(landmarks is not None for landmarks in sampled_landmarks)
        if usable_frames < self.window_size:
            print(f"Video contains {usable_frames} usable sampled frames; this model requires {self.window_size}. No predictions generated.")
            return pd.DataFrame(columns=[
                "frame_index", "prediction", "confidence",
                "motion_confidence", "gesture_confidence",
                "no_gesture_confidence", "move_confidence", "timestamp",
            ])

        for sampled_frame_number, landmarks in enumerate(
            tqdm(sampled_landmarks, desc="Predicting from landmarks", unit="frame")
        ):
            frame_number = sampled_frame_number * stride
            timestamp = frame_number / fps
            features = self.extract_features_from_landmarks(landmarks)
            if features is not None:
                try:
                    pred_probs = self.predict(features.reshape(1, -1))[0]
                except Exception as e:
                    raise RuntimeError(f"Prediction failed for frame {frame_number} at timestamp {timestamp:.2f}s: \n{e}")
                
                predicted_class = np.argmax(pred_probs)
                confidence = pred_probs[predicted_class]
                
                # Convert to gesture name
                gesture_name = self.gesture_labels[predicted_class]

                # Convert LightGBM output to align witht he CNN format
                if gesture_name == Labels.NOGESTURE:
                    gesture_conf = 1-confidence # gesture confidence is the 1-no gesture confidence                   
                    nogesture_conf = confidence # no gesture confidence is the confidence of the no gesture class
                    move_conf = 0.0
                elif gesture_name == Labels.GESTURE:
                    gesture_conf = confidence
                    move_conf = 0.0
                    nogesture_conf = 1-confidence
                elif gesture_name == Labels.MOVE: # TODO - do we need this?
                    gesture_conf = 0.0
                    move_conf = confidence
                    nogesture_conf = 1-confidence
                else:
                    raise ValueError(f"Unexpected gesture name '{gesture_name}' for frame {frame_number} at timestamp {timestamp:.2f}s")
                    
            else:
                nogesture_conf = 1.0
                gesture_conf = 0.0
                move_conf = 0.0

            prediction = get_prediction(
                nogesture_conf,
                gesture_conf,
                move_conf,
                self.config.thresholds.motion_threshold,
                self.config.thresholds.gesture_threshold
            )
            predictions.append(Row(
                frame_index=frame_number,
                prediction=prediction,
                confidence=gesture_conf,
                gesture_confidence=gesture_conf,
                no_gesture_confidence=nogesture_conf,
                move_confidence=move_conf,
                motion_confidence=gesture_conf,
                timestamp=timestamp
            ))

        # Convert to DataFrame
        results_df = pd.DataFrame(vars(prediction) for prediction in predictions)
        
        if results_df.empty:
            return pd.DataFrame(columns=[
                "frame_index", "prediction", "confidence",
                "motion_confidence", "gesture_confidence",
                "no_gesture_confidence", "move_confidence", "timestamp",
            ])

        return results_df

    def predict_video(
        self,
        video_path: str | Path,
        stride: int = 1,
        model_complexity: int = 1,
    ) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame, np.ndarray]:
        """LightGBM prediction method with CNN-compatible output."""
        if stride < 1:
            raise ValueError("stride must be atleast 1.")
        with open_video(video_path) as cap:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Processing video with LightGBM: {fps:.1f}fps, {total_frames} frames")

        self.reset_buffer()
        sampled_frames = (total_frames + stride - 1) // stride
        if total_frames > 0 and sampled_frames < self.window_size:
            print(f"Video contains {sampled_frames} sampled frames; this model requires {self.window_size}. No predictions generated.")
            return pd.DataFrame(), {"error": "Video too short for model window size"}, pd.DataFrame(), np.empty((0, self.n_features), dtype=np.float32), []
        
        predictions = []
        frame_number = 0
        valid_features = []  # Store extracted features for compatibility
        valid_timestamps = []
        
        with open_video(video_path) as cap, HolisticProcessor(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            smooth_landmarks=True,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        ) as processor:
            progress_bar = tqdm(total=total_frames or None, desc="Processing video frames", unit="frame")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                progress_bar.update(1)

                # Skip frames based on stride
                if frame_number % stride != 0:
                    frame_number += 1
                    continue

                timestamp = frame_number / fps

                # Extract features using LightGBM model
                features = self.extract_features_from_frame(frame, processor=processor)

                if features is not None:
                    # Store for compatibility
                    valid_features.append(features.tolist())
                    valid_timestamps.append(timestamp)

                    # Get prediction
                    pred_probs = self.predict(features.reshape(1, -1))[0]
                    predicted_class = np.argmax(pred_probs)
                    confidence = pred_probs[predicted_class]

                    # Convert to gesture name
                    gesture_name = self.gesture_labels[predicted_class]

                    # Convert LightGBM output to align witht he CNN format
                    if gesture_name == Labels.NOGESTURE:
                        gesture_conf = 1-confidence # gesture confidence is the 1-no gesture confidence
                        nogesture_conf = confidence # no gesture confidence is the confidence of the no gesture class
                        move_conf = 0.0
                    else:
                        # Distribute confidence based on gesture type
                        if gesture_name == Labels.MOVE:
                            gesture_conf = 0.0
                            move_conf = confidence
                            nogesture_conf = 1-confidence
                        else: #then its a a gesture
                            gesture_conf = confidence
                            move_conf = 0.0
                            nogesture_conf = 1-confidence

                    predictions.append(Row(
                        frame_index=frame_number,
                        prediction=gesture_name,
                        confidence=confidence,
                        motion_confidence=gesture_conf,
                        gesture_confidence=gesture_conf,
                        no_gesture_confidence=nogesture_conf,
                        move_confidence=move_conf,
                        timestamp=timestamp
                    ))

                frame_number += 1
            progress_bar.close()

        # Convert to DataFrame
        # vars is to convert to dict . TODO maybe add this as a method to Row class
        # sparse_results_df = pd.DataFrame(vars(p) for p in predictions)
        sparse_results_df = pd.DataFrame([prediction.to_dict() for prediction in predictions])
        
        if sparse_results_df.empty:
            if len(self.landmarks_buffer) < self.window_size:
                print(f"Video contains {len(self.landmarks_buffer)} usable sampled frames; this model requires {self.window_size}. No predictions generated.")
            return pd.DataFrame(), {"error": "No predictions generated"}, pd.DataFrame(), np.array([]), np.array([])
        
        print(f"Generated predictions for {len(sparse_results_df)} frames out of {total_frames} total frames.")
        # Apply thresholds (reuse existing logic)
        sparse_results_df[PredictionColumns.PREDICTION] = sparse_results_df.apply(
            lambda row: get_prediction(
                no_gesture_confidence=row[PredictionColumns.NO_GESTURE_CONFIDENCE],
                gesture_confidence=row[PredictionColumns.GESTURE_CONFIDENCE],
                move_confidence=row[PredictionColumns.MOVE_CONFIDENCE],
                motion_threshold=self.config.thresholds.motion_threshold,
                gesture_threshold=self.config.thresholds.gesture_threshold
            ),
            axis=1
        )
        print(f"Applied thresholds: motion_threshold={self.config.thresholds.motion_threshold}, gesture_threshold={self.config.thresholds.gesture_threshold}")

        # Create segments
        segments = create_segments(
            sparse_results_df,
            min_gap_s=self.config.thresholds.min_gap_s,
            min_length_s=self.config.thresholds.min_length_s
        )
        print(f"Created {len(segments)} segments based on predictions.")

        # Calculate statistics
        stats = {
            'average_motion': float(sparse_results_df[PredictionColumns.MOTION_CONFIDENCE].mean()),
            'average_gesture': float(sparse_results_df[PredictionColumns.GESTURE_CONFIDENCE].mean()),
            'average_move': float(sparse_results_df[PredictionColumns.MOVE_CONFIDENCE].mean()),
            'model_type': ModelNames.LIGHTGBM,
            'lightgbm_features': len(valid_features)
        }
        
        results_df = expand_predictions_to_frames(
            sparse_results_df,
            total_frames,
            fps
        )
        return results_df, stats, segments, np.array(valid_features), valid_timestamps