"""Generate mock NPZ training data for pipeline testing.

Creates a small dataset with the same structure as the output of build_dataset.py, but with random data.

Usage:
    python training/generate_mock_data.py output/mock_data.npz
"""

import argparse
from pathlib import Path

import numpy as np

from envisionhgdetector.features.landmarks import (
    LEFT_WRIST_INDEX,
    NUM_UPPER_BODY_LANDMARKS,
    POSE_LANDMARKS,
    RIGHT_WRIST_INDEX,
    WORLD_FEATURE_NAMES,
)
from envisionhgdetector.state import Labels

# Frame rate of the clips and the speaker names per corpus. One corpus is fast, so a model with a
# target_fps skips frames in it. SAGA and SAGAplus show the same people, and ZHUBO only one
CORPORA = {
    "SAGA": (25, "V{}"),
    "SAGAplus": (25, "V{}K2"),
    "Multisimo": (30, "S{}"),
    "Ecolang": (50, "ad{}"),
    "ZHUBO": (25, "1_{}"),
}


def generate_mock_dataset(output_path: Path, n_videos: int = 40) -> None:
    """Generate a mock dataset with n_videos clips per label.

    Structure per label:
        {label}_landmarks: object array with one float32 array of shape (n_frames, 33, 4) per clip
        {label}_metadata: object array with one dict per clip, with the annotated time
    """
    rng = np.random.default_rng(42)
    data = {}

    for label in (Labels.NOGESTURE, Labels.GESTURE):
        landmarks = np.empty(n_videos, dtype=object)
        metadata = np.empty(n_videos, dtype=object)

        for i in range(n_videos):
            n_frames = int(rng.integers(30, 200))
            clip = rng.standard_normal((n_frames, len(POSE_LANDMARKS), 4)).astype(np.float32)
            if label == Labels.GESTURE:
                # Move the wrists, so the models have something to learn
                wave = 0.5 * np.sin(np.linspace(0, 4 * np.pi, n_frames))
                clip[:, [LEFT_WRIST_INDEX, RIGHT_WRIST_INDEX], :3] += wave.reshape(-1, 1, 1)
            clip[:, :, 3] = rng.uniform(0.7, 1.0, clip.shape[:2])  # visibility
            if i % 7 == 0:
                clip[:3] = np.nan  # no person found in the first frames
            landmarks[i] = clip

            corpus = list(CORPORA)[i % len(CORPORA)]
            fps, speaker_name = CORPORA[corpus]
            padding = min(1.0, n_frames / fps / 3)  # as build_dataset.py --clips-info: up to 1 s before and after
            metadata[i] = {
                "annotated_start": padding,
                "annotated_end": n_frames / fps - padding,
                "video_name": f"{corpus}_video_{label}_{i}",
                "corpus": corpus,
                "speaker": speaker_name.format(i // len(CORPORA) + 1),
                "fps": fps,
                "n_frames": n_frames,
            }

        data[f"{label}_landmarks"] = landmarks
        data[f"{label}_metadata"] = metadata
        data[f"{label}_n_videos"] = n_videos
        data[f"{label}_n_frames"] = sum(len(clip) for clip in landmarks)
        data[f"{label}_n_landmarks"] = NUM_UPPER_BODY_LANDMARKS

    data["feature_names"] = np.array(WORLD_FEATURE_NAMES)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **data)
    print(f"Mock dataset saved to: {output_path} ({n_videos} clips per label)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate mock training data.")
    parser.add_argument("output_path", type=Path, help="Where to save the .npz file")
    generate_mock_dataset(parser.parse_args().output_path)
