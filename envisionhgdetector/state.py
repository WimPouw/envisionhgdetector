from typing import Optional
from dataclasses import dataclass
from typing import Literal, get_args

class DIRS:
    VIDEOS = "videos"
    INFERENCE = "inference"
    POSTPROCESSING = "postprocessing"
    SEGMENTS = "segments"
    ANALYSIS = "analysis"
    RETRACKED = "retracked"
    TRACKED_VIDEOS = "tracked_videos" # retracked/tracked_videos
    GESTURE_SEGMENTS = "gesture_segments"
    ASSETS = "assets"
    VIDEOS_RERENDERED = "videos_rerendered" # assets/videos_rerendered

class Labels:
    GESTURE = "Gesture"
    NOGESTURE = "NoGesture"
    MOVE = "Move"

# Color mapping for labels
color_map = {
    Labels.NOGESTURE: (50, 50, 50),      # Dark gray
    Labels.GESTURE: (0, 204, 204),        # Vibrant teal
    Labels.MOVE: (255, 94, 98)            # Soft coral red
}

LABELS_LITERAL = Literal[Labels.GESTURE, Labels.NOGESTURE, Labels.MOVE]
LABELS = get_args(LABELS_LITERAL)

class PredictionColumns:
    """Canonical prediction DataFrame column names."""

    FRAME_INDEX = "frame_index"
    PREDICTION = "prediction"
    CONFIDENCE = "confidence"
    MOTION_CONFIDENCE = "motion_confidence"
    GESTURE_CONFIDENCE = "gesture_confidence"
    NO_GESTURE_CONFIDENCE = "no_gesture_confidence"
    MOVE_CONFIDENCE = "move_confidence"
    TIMESTAMP = "timestamp"
    FRAME = "frame"
    WALL_CLOCK_TIME = "wall_clock_time"
    RAW_GESTURE = "raw_gesture"
    THRESHOLD = "threshold"
    PREDICTION_AVAILABLE = "prediction_available"
    SOURCE_FRAME_INDEX = "frame_idx"

# TODO - how do i join these 2
# maybe init and get names function or smth
@dataclass
class Row:
    frame_index: int
    prediction: LABELS_LITERAL
    confidence: float
    motion_confidence: float
    gesture_confidence: float
    no_gesture_confidence: float
    move_confidence: float
    timestamp: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            PredictionColumns.FRAME_INDEX: self.frame_index,
            PredictionColumns.PREDICTION: self.prediction,
            PredictionColumns.CONFIDENCE: self.confidence,
            PredictionColumns.MOTION_CONFIDENCE: self.motion_confidence,
            PredictionColumns.GESTURE_CONFIDENCE: self.gesture_confidence,
            PredictionColumns.NO_GESTURE_CONFIDENCE: self.no_gesture_confidence,
            PredictionColumns.MOVE_CONFIDENCE: self.move_confidence,
            PredictionColumns.TIMESTAMP: self.timestamp
        }

class SegmentColumns:
    """Canonical segment DataFrame column names."""

    START_TIME = "start_time"
    START_FRAME_IDX = "start_frame_idx"
    END_TIME = "end_time"
    END_FRAME_IDX = "end_frame_idx"
    PREDICTION = "prediction"
    SEGMENT_IDX = "segment_idx"
    DURATION = "duration"
    LABEL_ID = "labelid"



class ModelNames:
    """Canonical model identifiers."""

    CNN_B = "cnn_b"
    LIGHTGBM = "lightgbm"
VALID_MODEL_NAMES_LITERAL = Literal[ModelNames.CNN_B, ModelNames.LIGHTGBM]
VALID_MODEL_NAMES = get_args(VALID_MODEL_NAMES_LITERAL)



class StatsKeys:
    """Canonical statistics dictionary keys."""

    MODEL_TYPE = "model_type"
    AVERAGE_MOTION = "average_motion"
    AVERAGE_GESTURE = "average_gesture"
    AVERAGE_MOVE = "average_move"
    CNN_WEIGHT = "cnn_weight"
    LIGHTGBM_WEIGHT = "lgbm_weight"
