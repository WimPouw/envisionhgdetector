# envisionhgdetector/envisionhgdetector/preprocessing.py
"""Read a video and extract the features of every frame, for the CNN."""

from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm
from ...features.registry import get_feature_set
from ...mediapipe_processing import HolisticProcessor, holistic
from ...utils import open_video


class VideoSegment(Enum):
    """Video segment selection for processing."""
    BEGINNING = "beginning"
    MIDDLE = "middle"
    END = "end"
    LAST = "last"


# ============================================================================
# MAIN FEATURE EXTRACTION
# ============================================================================

def video_to_landmarks(
    video_path: str | Path,
    feature_set: str,
    max_num_frames: Optional[int] = None,
    video_segment: VideoSegment = VideoSegment.BEGINNING,
    end_padding: bool = True,
    drop_consecutive_duplicates: bool = False,
    model_complexity: int = 1,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """
    Extract landmarks from video frames at 25 fps.
    
    Args:
        video_path: Path to video file
        feature_set: Name of a feature set with one row per frame, e.g. "world"
        max_num_frames: Maximum frames to process
        video_segment: Which part of video to process
        end_padding: Pad output to max_num_frames if needed
        drop_consecutive_duplicates: Skip duplicate frames

    Returns:
        Tuple of (features_list, timestamps, frame_indices)
    """
    extract = get_feature_set(feature_set).extract

    assert video_segment in VideoSegment

    valid_frame_count = 0
    prev_features: List[float] = []
    landmarks: List[List[float]] = []
    frame_indices: List[int] = []
    frame_timestamps = []
    frame_number = 0
    processed_frame_count = 0

    with open_video(video_path) as cap, HolisticProcessor(
        model_complexity=model_complexity
    ) as holistic:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, round(fps / 25)) if fps > 0 else 1
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = tqdm(total=total_frames, desc="Processing frames")
        while cap.isOpened():
            ret, bgr_frame = cap.read()
            if not ret:
                break

            if frame_number % frame_interval == 0:
                processed_frame_count += 1

            if frame_number % frame_interval != 0:
                pbar.update(1)
                frame_number += 1
                continue

            if max_num_frames and video_segment == VideoSegment.BEGINNING and valid_frame_count >= max_num_frames:
                break

            results = holistic.process_frame(bgr_frame)

            h, w, _ = bgr_frame.shape

            features = extract(results, w, h)

            if features is not None:
                if drop_consecutive_duplicates and prev_features and np.array_equal(
                        np.round(features, decimals=2),
                        np.round(prev_features, decimals=2)):
                    pbar.update(1)
                    frame_number += 1
                    continue

                landmarks.append(features)
                frame_timestamps.append(frame_number / fps if fps > 0 else 0.0)
                frame_indices.append(frame_number)
                prev_features = features
                valid_frame_count += 1

            pbar.update(1)
            frame_number += 1
                
        pbar.close()

        if not landmarks:
            return [], [], []

        if max_num_frames and video_segment == VideoSegment.LAST:
            landmarks = landmarks[-max_num_frames:]
            frame_timestamps = frame_timestamps[-max_num_frames:]
            frame_indices = frame_indices[-max_num_frames:]

        if max_num_frames and end_padding and len(landmarks) < max_num_frames:
            last = landmarks[-1]
            landmarks = landmarks + [last] * (max_num_frames - len(landmarks))
            if frame_timestamps:
                last_time = frame_timestamps[-1]
                time_step = 1.0 / 25.0
                for i in range(1, max_num_frames - len(frame_timestamps) + 1):
                    frame_timestamps.append(last_time + i * time_step)
                    frame_indices.append(frame_indices[-1])

        return landmarks, frame_timestamps, frame_indices


# ============================================================================
# VIDEO PROCESSOR CLASS
# ============================================================================

class VideoProcessor:
    """Handles video processing and feature extraction."""
    
    def __init__(self, seq_length: int, feature_set: str):
        """
        Initialize processor.
        
        Args:
            seq_length: Window size for sequences
            feature_set: Name of a feature set with one row per frame, e.g. "world"
        """
        if get_feature_set(feature_set).per_window:
            raise ValueError(f"Feature set {feature_set!r} has one row per window; the CNN needs one row per frame.")
        self.seq_length = seq_length
        self.feature_set = feature_set
        self.mp_holistic = holistic
        
    def process_video(
        self, video_path: str | Path, model_complexity: int = 1
    ) -> Tuple[List[List[float]], List[float], List[int]]:
        """
        Process video and extract landmarks features.
        """
        features_list, timestamps, frame_indices = video_to_landmarks(
            video_path=video_path, 
            max_num_frames=None,
            video_segment=VideoSegment.BEGINNING,
            feature_set=self.feature_set,
            model_complexity=model_complexity,
        )
        
        return features_list, timestamps, frame_indices
