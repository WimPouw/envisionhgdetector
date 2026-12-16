"""Landmark names and indices shared by training and inference."""

import numpy as np

# The 33 MediaPipe pose landmarks. A landmark's position in the list is its MediaPipe index.
POSE_LANDMARKS = [
    "NOSE",
    "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR",
    "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX",
    "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]

# The models use only the upper body: the first 23 landmarks, from nose to thumbs.
NUM_UPPER_BODY_LANDMARKS = 23
UPPER_BODY_LANDMARKS = POSE_LANDMARKS[:NUM_UPPER_BODY_LANDMARKS]
UPPER_BODY_INDICES = list(range(NUM_UPPER_BODY_LANDMARKS))

# Values per landmark, in this order. Together they form one landmark frame (23 x 4 = 92 values).
LANDMARK_DIMENSIONS = ["X", "Y", "Z", "visibility"]
WORLD_FEATURE_NAMES = [
    f"{landmark}_{dimension}"
    for landmark in UPPER_BODY_LANDMARKS
    for dimension in LANDMARK_DIMENSIONS
]
NUM_WORLD_FEATURES = len(WORLD_FEATURE_NAMES)

# Landmarks used by the engineered features
LEFT_WRIST_INDEX = 15
RIGHT_WRIST_INDEX = 16
ARM_INDICES = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists
ARM_AND_FINGER_INDICES = ARM_INDICES + [17, 18, 19, 20, 21, 22]  # plus pinkies, index fingers, thumbs


def to_landmark_frames(world_landmarks: np.ndarray) -> np.ndarray:
    """Convert pose world landmarks of a video to landmark frames.

    Args:
        world_landmarks: Array of shape (n_frames, n_landmarks, 4), with at least
            the 23 upper-body landmarks.

    Returns:
        float32 array of shape (n_frames, 92). NaN values are kept.
    """
    world_landmarks = np.asarray(world_landmarks, dtype=np.float32)
    if (
        world_landmarks.ndim != 3
        or world_landmarks.shape[1] < NUM_UPPER_BODY_LANDMARKS
        or world_landmarks.shape[2] != len(LANDMARK_DIMENSIONS)
    ):
        raise ValueError(
            f"Expected landmarks with shape (n_frames, {NUM_UPPER_BODY_LANDMARKS} or more, "
            f"{len(LANDMARK_DIMENSIONS)}), got {world_landmarks.shape}."
        )
    upper_body = world_landmarks[:, :NUM_UPPER_BODY_LANDMARKS, :]
    return upper_body.reshape(len(upper_body), NUM_WORLD_FEATURES)
