import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

from envisionhgdetector import GestureDetector
from envisionhgdetector.config_schema import Thresholds
from envisionhgdetector.state import Labels, ModelNames, PredictionColumns, StatsKeys
from envisionhgdetector.utils import create_elan_file, create_segments, get_prediction, postprocess_predictions, process_each_file, return_path


def combine_predictions(
    cnn_results: pd.DataFrame,
    lgbm_results: pd.DataFrame,
    cnn_weight: float,
    lgbm_weight: float,
    gesture_threshold: float,
) -> pd.DataFrame:
    """Combine the predictions of both models for one video.

    The combined gesture probability of a frame is the weighted mean of the two models. If only one
    model has a result for the frame, its probability is used.

    Args:
        cnn_results, lgbm_results: Predictions of the same video, see utils.create_predictions

    Returns:
        The same columns as one model has, for the combined result, followed by the final label, the
        label before post-processing and the gesture probability of each model, e.g. cnn_b_prediction
    """
    cnn_results, lgbm_results = cnn_results.reset_index(drop=True), lgbm_results.reset_index(drop=True)
    if not cnn_results[PredictionColumns.FRAME_INDEX].equals(lgbm_results[PredictionColumns.FRAME_INDEX]):
        raise ValueError("The predictions of the two models are not for the same frames.")

    probability_sum = np.zeros(len(cnn_results))
    weight_sum = np.zeros(len(cnn_results))
    for results, weight in ((cnn_results, cnn_weight), (lgbm_results, lgbm_weight)):
        probabilities = results[PredictionColumns.GESTURE_CONFIDENCE].to_numpy(dtype=float)
        available = ~np.isnan(probabilities)
        probability_sum[available] += weight * probabilities[available]
        weight_sum[available] += weight
    gesture = np.full(len(cnn_results), np.nan)  # NaN: no model has a result for this frame
    np.divide(probability_sum, weight_sum, out=gesture, where=weight_sum > 0)

    labels = np.array([get_prediction(probability, gesture_threshold) for probability in gesture], dtype=object)
    combined = pd.DataFrame({
        PredictionColumns.FRAME_INDEX: cnn_results[PredictionColumns.FRAME_INDEX],
        PredictionColumns.TIMESTAMP: cnn_results[PredictionColumns.TIMESTAMP],
        PredictionColumns.PREDICTION: labels,
        PredictionColumns.CONFIDENCE: np.where(labels == Labels.GESTURE, gesture, 1 - gesture),
        PredictionColumns.GESTURE_CONFIDENCE: gesture,
        PredictionColumns.NO_GESTURE_CONFIDENCE: 1 - gesture,
        PredictionColumns.PREDICTION_AVAILABLE: ~np.isnan(gesture),
    })
    for model_name, results in ((ModelNames.CNN_B, cnn_results), (ModelNames.LIGHTGBM, lgbm_results)):
        for column in (PredictionColumns.PREDICTION, PredictionColumns.RAW_PREDICTION, PredictionColumns.GESTURE_CONFIDENCE):
            combined[f"{model_name}_{column}"] = results[column]
    return combined


# TODO - create elan checks if model column exists and creates separate tiers for each model (CNN, LightGBM)
# do we implement that?

class CombinedGestureDetector:
    """Detects gestures with the weighted mean of the gesture probabilities of the CNN and LightGBM."""

    def __init__(self,
        cnn_weight: float = 0.5,
        lgbm_weight: float = 0.5,
        cnn_config_path: Optional[str | Path] = None,
        lightgbm_config_path: Optional[str | Path] = None,
        cnn_weights_path: Optional[str | Path] = None,
        lightgbm_weights_path: Optional[str | Path] = None,
        thresholds: Optional[Thresholds] = None
        ):
        """
        Args:
            cnn_weight, lgbm_weight: How much each model counts. Only their ratio matters.
            thresholds: Used for the combined result and for the separate results of both models
        """
        if cnn_weight < 0 or lgbm_weight < 0 or cnn_weight + lgbm_weight == 0:
            raise ValueError("Model weights must be non-negative and not both zero.")
        self.thresholds = Thresholds() if thresholds is None else thresholds
        self.cnn_detector = GestureDetector(model_type=ModelNames.CNN_B, config_path=cnn_config_path, weights_path=cnn_weights_path, thresholds=self.thresholds)
        self.lgbm_detector = GestureDetector(model_type=ModelNames.LIGHTGBM, config_path=lightgbm_config_path, weights_path=lightgbm_weights_path, thresholds=self.thresholds)
        self.cnn_weight = cnn_weight
        self.lgbm_weight = lgbm_weight

    def predict_video(self, video_path: str | Path, stride: int = 1):
        """
        Predict gestures in a video using both CNN and LightGBM models and combine the results.

        Args:
            video_path: Path to the input video file.

        Returns:
            Tuple of combined results, statistics, segments, raw predictions,
            and timestamps. The first two model result tuples are retained on
            the instance for comparison.
        """
        cnn_output = self.cnn_detector.predict_video(video_path, stride)
        lgbm_output = self.lgbm_detector.predict_video(video_path, stride)

        cnn_results, cnn_stats, _, cnn_features, cnn_timestamps = cnn_output
        lgbm_results, lgbm_stats, _, lgbm_features, lgbm_timestamps = lgbm_output

        combined_results = self._combine(cnn_results, lgbm_results)
        segments = create_segments(combined_results)

        stats = {
            StatsKeys.MODEL_TYPE: "combined",
            "cnn_stats": cnn_stats,
            "lightgbm_stats": lgbm_stats,
            StatsKeys.AVERAGE_GESTURE: float(combined_results["gesture_confidence"].mean()),
            StatsKeys.CNN_WEIGHT: self.cnn_weight,
            StatsKeys.LIGHTGBM_WEIGHT: self.lgbm_weight,
        }

        raw_predictions = combined_results[["gesture_confidence"]].to_numpy()
        timestamps = combined_results["timestamp"].tolist()

        self.last_cnn_output = cnn_output
        self.last_lgbm_output = lgbm_output
        self.last_cnn_features = cnn_features
        self.last_lgbm_features = lgbm_features
        self.last_cnn_timestamps = cnn_timestamps
        self.last_lgbm_timestamps = lgbm_timestamps

        return combined_results, stats, segments, raw_predictions, timestamps

    def process_video(
        self,
        video_path: str | Path,
        output_folder: str | Path,
        elan_only: bool = False,
        stride: int = 1,
    ) -> Dict[str, object]:
        """Save fused predictions/segments and per-model segments for later rendering.

        Raises an error if the video cannot be processed. A video without a person is not an error.
        """
        video_path = Path(video_path)
        output_folder = Path(output_folder)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        video_name = video_path.stem
        predictions, stats, segments, _, timestamps = self.predict_video(
            video_path,
            stride=stride,
        )
        output_folder.mkdir(parents=True, exist_ok=True)
        if not elan_only:
            predictions_path = return_path("predictions", output_folder, video_name)
            segments_path = return_path("segments", output_folder, video_name)
            predictions.to_csv(predictions_path, index=False)
            segments.to_csv(segments_path, index=False)

            for model_name in (ModelNames.CNN_B, ModelNames.LIGHTGBM):
                prediction_column = f"{model_name}_{PredictionColumns.PREDICTION}"
                model_predictions = predictions[[
                    PredictionColumns.FRAME_INDEX,
                    PredictionColumns.TIMESTAMP,
                    prediction_column,
                ]].rename(columns={prediction_column: PredictionColumns.PREDICTION})
                model_segments = create_segments(model_predictions)
                model_segments_path = return_path(
                    "segments", output_folder, video_name, model_name=model_name,
                )
                model_segments.to_csv(model_segments_path, index=False)

            if hasattr(self, "last_cnn_features") and len(self.last_cnn_features) > 0:
                np.save(
                    return_path("features", output_folder, video_name, model_name="cnn"),
                    np.asarray(self.last_cnn_features),
                )
            if hasattr(self, "last_lgbm_features") and len(self.last_lgbm_features) > 0:
                np.save(
                    return_path("features", output_folder, video_name, model_name="lightgbm"),
                    np.asarray(self.last_lgbm_features),
                )


        elan_path = return_path("elan", output_folder, video_name)
        create_elan_file(
            video_path=video_path,
            output_path=elan_path,
            segments_df=segments,
        )

        return {
            "stats": stats,
            "output_path": elan_path,
        }

    def process_folder(
        self,
        input_folder: str | Path,
        output_folder: str | Path,
        video_pattern: str = "*.mp4",
        stride: int = 1,
    ) -> Dict[str, Dict[str, object]]:
        """Process every matching video with both models. A failed video does not stop the others.

        Returns:
            One dict per file name, as from process_video, plus "error": the reason if the video failed, else None
        """
        input_folder = Path(input_folder)
        output_folder = Path(output_folder)
        if not input_folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {input_folder}")
        output_folder.mkdir(parents=True, exist_ok=True)
        video_paths = [
            path for path in input_folder.glob(video_pattern)
            if not path.name.startswith(".")  # hidden files, e.g. "._video.mp4" from macOS
        ]
        results = process_each_file(
            video_paths,
            lambda path: self.process_video(path, output_folder, stride=stride),
            output_folder,
        )
        no_result = {"stats": None, "output_path": None}  # for failed videos
        return {path.name: {**no_result, **result} for path, result in results.items()}

    def predict_labels_from_landmarks(
        self,
        landmarks_per_frame: np.ndarray,
        fps: float,
        stride: int = 1,
    ) -> pd.DataFrame:
        """Predict and combine labels from pre-extracted world landmarks."""
        landmarks = np.asarray(landmarks_per_frame)
        if landmarks.ndim != 2 or landmarks.shape[1] != 92:
            raise ValueError("Expected landmarks with shape (n_frames, 92).")
        if fps <= 0:
            raise ValueError("fps must be greater than zero.")
        cnn_results = self.cnn_detector.predict_labels_from_landmarks(
            landmarks,
            stride=stride,
            fps=fps,
        )

        lgbm_results = self.lgbm_detector.predict_labels_from_landmarks(
            landmarks,
            fps=fps,
            stride=stride,
        )

        return self._combine(cnn_results, lgbm_results)

    def _combine(self, cnn_results: pd.DataFrame, lgbm_results: pd.DataFrame) -> pd.DataFrame:
        """Combine the predictions of both models and post-process the combined label."""
        combined = combine_predictions(
            cnn_results, lgbm_results, self.cnn_weight, self.lgbm_weight, self.thresholds.gesture_threshold
        )
        return postprocess_predictions(combined, self.thresholds.min_gap_s, self.thresholds.min_length_s)

    def reset(self) -> None:
        """Reset state held by both underlying model detectors."""
        if hasattr(self.cnn_detector.model, "reset_buffer"):
            self.cnn_detector.model.reset_buffer()
        if hasattr(self.lgbm_detector.model, "reset_buffer"):
            self.lgbm_detector.model.reset_buffer()
