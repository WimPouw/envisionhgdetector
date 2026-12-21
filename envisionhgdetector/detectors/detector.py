# envisionhgdetector/detector.py
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from envisionhgdetector.config_schema import Thresholds
from envisionhgdetector.default_config import load_model_config
from envisionhgdetector.state import VALID_MODEL_NAMES, ModelNames, PredictionColumns, StatsKeys
from envisionhgdetector.utils import create_elan_file, create_segments, find_videos, postprocess_predictions, process_each_file, return_path
from envisionhgdetector import CNNGestureModel, LightGBMGestureModel


# suppress warnings
import logging
logging.getLogger("moviepy").setLevel(logging.WARNING)

class GestureDetector():
    """Main class for gesture detection in videos - supports CNN, LightGBM, and Combined models."""
    def __init__(
        self,
        model_type: str,
        config_path: Optional[str | Path] = None,
        weights_path: Optional[str | Path] = None,
        thresholds: Optional[Thresholds] = None
    ):
        """
        Initialize detector with model type selection.
        
        Args:
            model_type: "cnn_b" or "lightgbm"
            config_path: Optional path to model config file
            weights_path: Optional path to model weights file
            thresholds: Optional Thresholds object for model thresholds
        """
        if thresholds is None:
            thresholds = Thresholds()  # Use default thresholds if none provided
        self.thresholds = thresholds

        self.model_type = model_type
        if self.model_type not in VALID_MODEL_NAMES:
            raise ValueError(f"Unknown model type: {model_type}. Use one of {VALID_MODEL_NAMES}.")

        self.config = load_model_config(self.model_type, self.thresholds, config_path, weights_path)

        MODEL_CLASS_MAPPING = {
            ModelNames.CNN_B: CNNGestureModel,
            ModelNames.LIGHTGBM: LightGBMGestureModel
        }   
        self.model = MODEL_CLASS_MAPPING[self.model_type](self.config)
        print(f"Initialized {self.model_type} gesture detector")
                
    def predict_video(self, video_path: str | Path, stride: int = 1) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame, np.ndarray, List[float]]:
        """Predict a video with one row per video frame.

        Returns:
            Predictions, statistics, segments, features of the model, and the time of each frame.
            The features also have one row per video frame, NaN for frames without features.
        """
        predictions, features = self.model.predict_video(video_path, stride)
        predictions = postprocess_predictions(predictions, self.thresholds.min_gap_s, self.thresholds.min_length_s)
        segments = create_segments(predictions)
        print(f"Created {len(segments)} segments from predictions.")

        stats = {
            StatsKeys.AVERAGE_GESTURE: float(predictions[PredictionColumns.GESTURE_CONFIDENCE].mean()),
            StatsKeys.MODEL_TYPE: self.model_type,
        }
        if self.model_type == ModelNames.LIGHTGBM:
            stats["lightgbm_features"] = int((~np.isnan(features).all(axis=1)).sum())  # frames with features
        return predictions, stats, segments, features, predictions[PredictionColumns.TIMESTAMP].tolist()

    def predict_labels_from_landmarks(self, landmarks_per_frame: np.ndarray, fps: float, stride: int = 1) -> pd.DataFrame:
        """Predict from landmarks with one row per video frame, post-processed as in predict_video."""
        predictions = self.model.predict_video_from_landmarks(landmarks_per_frame, fps, stride)
        return postprocess_predictions(predictions, self.thresholds.min_gap_s, self.thresholds.min_length_s)
    
    def process_video(self, video_path: str | Path, output_folder: str | Path, elan_only: bool = False) -> Dict:
        """Detect gestures in one video and save the results.

        Raises an error if the video cannot be processed. A video without a person is not an error.

        Returns:
            Dict with "stats" and "output_path" (the ELAN file)
        """
        print("Elan only flag is set to:", elan_only)
        video_path = Path(video_path)
        output_folder = Path(output_folder)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        video_name = video_path.stem
        print(f"\nProcessing {video_name} with {self.model_type} model...")
        print("Extracting features and model inferencing...")
        predictions_df, stats, segments, features, _ = self.predict_video(video_path)

        output_folder.mkdir(parents=True, exist_ok=True)
        if not elan_only:
            # Save predictions
            predictions_save_path = return_path("predictions", output_folder, video_name)
            predictions_df.to_csv(predictions_save_path, index=False)
            print(f"Saved predictions to {predictions_save_path}")
            
            # Save segments
            segments_save_path = return_path("segments", output_folder, video_name)
            segments.to_csv(segments_save_path, index=False)
            print(f"Saved segments to {segments_save_path}")

            # Save features
            features_save_path = return_path("features", output_folder, video_name)
            np.save(features_save_path, features)
            print(f"Saved features to {features_save_path}")

        print("Generating ELAN file...")
        elan_save_path = return_path("elan", output_folder, video_name)
        create_elan_file(
            video_path=video_path,
            segments_df=segments,
            output_path=elan_save_path,
        )
        print(f"Done processing {video_name} with {self.model_type}")
        return {"stats": stats, "output_path": elan_save_path}
    
    def process_folder(self, input_folder: str | Path, output_folder: str | Path, video_pattern: str = "*.mp4", elan_only: bool = False) -> Dict[str, Dict]:
        """Process all videos in a folder and its subfolders. A failed video does not stop the others.

        Returns:
            One dict per video name, as from process_video, plus "error": the reason if the video failed, else None
        """
        input_folder = Path(input_folder)
        output_folder = Path(output_folder)
        if not input_folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {input_folder}")
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # Get all videos
        videos = find_videos(input_folder, output_folder, video_pattern)
        
        results = process_each_file(videos, lambda path: self.process_video(path, output_folder, elan_only), output_folder)
        no_result = {"stats": None, "output_path": None}  # for failed videos
        return {path.stem: {**no_result, **result} for path, result in results.items()}
