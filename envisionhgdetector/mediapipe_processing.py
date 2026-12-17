"""MediaPipe setup, and the extraction of features from video frames.

All models extract their features with extract_video_features. Each model calls it separately, so
combined mode runs MediaPipe once per model. This costs time, but a model can choose its own
frames: MediaPipe uses earlier frames to find and smooth the landmarks, so the landmarks of a
frame depend on which frames it has seen before.
"""

from pathlib import Path
from typing import List, NamedTuple

import cv2
import mediapipe as mp
from tqdm import tqdm

from .features.registry import FeatureSet
from .utils import open_video

holistic = mp.solutions.holistic
pose = mp.solutions.pose
drawing_utils = mp.solutions.drawing_utils


class _MediaPipeProcessor:
    """Own one MediaPipe solution instance for a video or camera session."""

    def __init__(self, solution, **options):
        self._solution = solution  # MediaPipe class, e.g. holistic.Holistic
        self.options = options  # its settings
        self._instance = None  # exists only inside the with block

    def __enter__(self):
        self._instance = self._solution(**self.options)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self._instance is not None:
                self._instance.close()
        finally:
            self._instance = None

    def process_frame(self, bgr_frame):
        """Convert a BGR frame to RGB and return the raw MediaPipe result."""
        if self._instance is None:
            raise RuntimeError("MediaPipe processor must be opened before processing frames")
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False  # lets MediaPipe use the frame without copying it
        return self._instance.process(rgb_frame)


class HolisticProcessor(_MediaPipeProcessor):
    """MediaPipe Holistic (pose, face and hands) with the settings used by all models.

    Args:
        min_detection_confidence: How certain MediaPipe must be (0 to 1) to accept that it found a person.
        min_tracking_confidence: How certain it must be (0 to 1) to follow the person to the next
            frame. Below this, it searches for the person again.
    """

    def __init__(self, min_detection_confidence: float, min_tracking_confidence: float):
        super().__init__(
            holistic.Holistic,
            static_image_mode=False,  # video: use earlier frames
            model_complexity=1,  # 0 is fastest, 2 most accurate
            smooth_landmarks=True,  # less jitter between frames
            enable_segmentation=False,  # no mask of the person
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )


class PoseProcessor(_MediaPipeProcessor):
    """MediaPipe Pose, for tracking the pose again after detection."""

    def __init__(
        self,
        model_complexity: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        enable_segmentation: bool,
    ):
        super().__init__(
            pose.Pose,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=enable_segmentation,
        )


class VideoFeatures(NamedTuple):
    """Features of the frames that show a person, and how many frames were read."""

    features: List[List[float]]  # one row per frame
    timestamps: List[float]  # seconds
    frame_indices: List[int]  # positions in the video
    n_frames: int  # all frames of the video
    n_sampled_frames: int  # frames given to MediaPipe


def extract_video_features(
    video_path: str | Path,
    feature_set: FeatureSet,
    frame_step: int,
    min_detection_confidence: float,
    min_tracking_confidence: float,
) -> VideoFeatures:
    """Run MediaPipe on a video and compute a feature set with one row per frame.

    frame_step is the step between the frames that are used: 1 uses every frame, 2 every second
    frame. Frames without a person are left out; features is empty if no person was found.
    """
    if frame_step < 1:
        raise ValueError(f"frame_step must be at least 1, got {frame_step}.")

    features, timestamps, frame_indices = [], [], []
    n_frames = n_sampled_frames = 0
    with open_video(video_path) as cap, HolisticProcessor(
        min_detection_confidence, min_tracking_confidence
    ) as processor:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        with tqdm(total=total_frames if total_frames > 0 else None, desc="Processing video frames", unit="frame") as progress_bar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if n_frames % frame_step == 0:
                    n_sampled_frames += 1
                    height, width = frame.shape[:2]
                    frame_features = feature_set.extract(processor.process_frame(frame), width, height)
                    if frame_features is not None:
                        features.append(frame_features)
                        timestamps.append(n_frames / fps)
                        frame_indices.append(n_frames)
                n_frames += 1
                progress_bar.update(1)

    return VideoFeatures(features, timestamps, frame_indices, n_frames, n_sampled_frames)
