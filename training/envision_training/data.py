"""Shared data loading, speaker folds, and sequence utilities.

Extracted from the duplicated code in R2_Hypersearch*.py and R2_Best*.py.
This is the single implementation — no more copy-paste across scripts.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

def normalize_path(path_str: str) -> Path:
    """Normalize a path string to a Path object, handling Windows paths on Linux.
    handles both / and \ separators, and resolves to an absolute path."""
    return Path(PureWindowsPath(path_str).as_posix()).resolve()


def load_structured_dataset(config_data: dict) -> Dict[str, Any]:
    """Load v3 structured dataset with metadata.

    Args:
        config_data: Dictionary containing the configuration data for the dataset.

    Returns:
        Dictionary with keys like 'Gesture_landmarks', 'Gesture_metadata', etc.
    """
    npz_path = config_data.npz_path
    if npz_path is None:
        raise ValueError("npz_path is required in config_data")

    labels = config_data.class_labels
    num_features = config_data.num_features
    num_landmarks = config_data.num_landmarks

    npz_path = normalize_path(npz_path)
    print(f"Resolved path: {npz_path}")
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    result: Dict[str, Any] = {}
    for key in data.files:
        result[key] = data[key]
        if key.endswith("_metadata"):
            result[key] = list(data[key])
        elif key == "feature_names":
            result[key] = list(data[key])

    for label in labels:
        landmark_key = f"{label}_landmarks"
        print(f"Processing landmarks for key: {landmark_key}")
        if landmark_key not in result:
            continue

        landmarks = result[landmark_key]
        # TODO temporarily convert nan to 0. more robust handling required
        for idx, video in enumerate(landmarks):
            video = video[:, :num_landmarks, :]  # (n_frames, 23, 4) - trim to 23 landmarks
            video = video.reshape(-1, num_features)  # (n_frames, 92) - reshape to 92 features
            video = np.nan_to_num(video, nan=0.0, posinf=0.0, neginf=0.0)  # Replace NaN/Inf with 0
            landmarks[idx] = video

    return result


def normalize_speaker_id(meta: Dict[str, Any]) -> str:
    """Create a consistent speaker identifier from metadata.

    Combines corpus + speaker to ensure uniqueness across corpora.
    """
    corpus = meta.get("corpus", "unknown")
    speaker = meta.get("speaker", meta.get("speaker_id", "unknown"))
    return f"{corpus}_{speaker}"


def get_speaker_video_map(
    dataset: Dict[str, Any],
    labels: Tuple[str, ...],
    min_length: int = 25,
) -> Dict[str, Dict[str, List[int]]]:
    """Build speaker → label → video indices mapping.

    Args:
        dataset: Loaded NPZ dataset.
        labels: Class labels to include.
        min_length: Minimum video length (frames) to include.

    Returns:
        Nested dict: speaker_id → label → [video_indices].
    """
    speaker_map: Dict[str, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for label in labels:
        landmarks_key = f"{label}_landmarks"
        metadata_key = f"{label}_metadata"

        if landmarks_key not in dataset:
            continue

        landmarks = dataset[landmarks_key]
        metadata = dataset[metadata_key]

        for idx, meta in enumerate(metadata):
            video = landmarks[idx]
            if len(video) < min_length:
                continue

            speaker_id = normalize_speaker_id(meta)
            speaker_map[speaker_id][label].append(idx)

    return dict(speaker_map)


def create_speaker_folds(
    speaker_map: Dict[str, Dict[str, List[int]]],
    n_folds: int = 3,
    seed: int = 42,
) -> List[List[str]]:
    """Create speaker-independent folds for cross-validation.

    Groups speakers so that no speaker appears in both train and val.
    Attempts to balance the number of videos across folds.

    Args:
        speaker_map: Output of get_speaker_video_map().
        n_folds: Number of CV folds.
        seed: Random seed for reproducibility.

    Returns:
        List of folds, where each fold is a list of speaker IDs.
    """
    rng = np.random.default_rng(seed)

    # Count total videos per speaker
    speaker_counts = {
        speaker: sum(len(indices) for indices in labels.values())
        for speaker, labels in speaker_map.items()
    }

    # Sort by count (descending) for greedy balancing
    sorted_speakers = sorted(
        speaker_counts.keys(), key=lambda s: speaker_counts[s], reverse=True
    )

    # Greedy assignment: put each speaker in the fold with fewest videos
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds

    for speaker in sorted_speakers:
        smallest_fold = int(np.argmin(fold_sizes))
        folds[smallest_fold].append(speaker)
        fold_sizes[smallest_fold] += speaker_counts[speaker]

    # Shuffle within each fold for randomness
    for fold in folds:
        rng.shuffle(fold)

    return folds


def extract_videos_for_speakers(
    dataset: Dict[str, Any],
    speaker_ids: List[str],
    labels: Tuple[str, ...],
    min_length: int = 25,
    num_features: int = 92,
    n_landmarks: int = 23,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[str]]]:
    """Extract video data for a specific set of speakers.

    Args:
        dataset: Loaded NPZ dataset.
        speaker_ids: Speaker IDs to include.
        labels: Class labels to include.
        min_length: Minimum video length.

    Returns:
        Tuple of (videos_dict, corpus_info_dict).
    """
    speaker_set = set(speaker_ids)
    videos: Dict[str, List[np.ndarray]] = {label: [] for label in labels}
    corpus_info: Dict[str, List[str]] = {label: [] for label in labels}

    for label in labels:
        landmarks_key = f"{label}_landmarks"
        metadata_key = f"{label}_metadata"

        if landmarks_key not in dataset:
            continue

        landmarks = dataset[landmarks_key]
        metadata = dataset[metadata_key]

        for idx, meta in enumerate(metadata):
            video = landmarks[idx]
            # video = video[:, :n_landmarks, :]  # (n_frames, 23, 4) - trim to 23 landmarks
            # video = video.reshape(-1, num_features)  # (n_frames, 92) - reshape to 92 features

            if len(video) < min_length:
                continue

            speaker_id = normalize_speaker_id(meta)
            if speaker_id in speaker_set:
                videos[label].append(video)
                corpus_info[label].append(meta["corpus"])

    return videos, corpus_info


def extract_all_videos(
    dataset: Dict[str, Any],
    labels: Tuple[str, ...],
    min_length: int = 25,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[str]]]:
    """Extract ALL videos from dataset (no speaker split).

    Used for final model training on all data.
    """
    videos: Dict[str, List[np.ndarray]] = {label: [] for label in labels}
    corpus_info: Dict[str, List[str]] = {label: [] for label in labels}

    for label in labels:
        landmarks_key = f"{label}_landmarks"
        metadata_key = f"{label}_metadata"

        if landmarks_key not in dataset:
            continue

        landmarks = dataset[landmarks_key]
        metadata = dataset[metadata_key]

        for idx, meta in enumerate(metadata):
            video = landmarks[idx]
            if len(video) < min_length:
                continue

            videos[label].append(video)
            corpus_info[label].append(meta["corpus"])

    return videos, corpus_info


def create_holdout_split(
    speaker_map: Dict[str, Dict[str, List[int]]],
    test_ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Split speakers into train/test sets (speaker-independent).

    Uses greedy balancing to ensure the test set has approximately
    test_ratio of the total videos. No speaker appears in both sets.

    Args:
        speaker_map: Output of get_speaker_video_map().
        test_ratio: Fraction of videos to reserve for testing.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_speakers, test_speakers).
    """
    rng = np.random.default_rng(seed)

    speaker_counts = {
        speaker: sum(len(indices) for indices in labels.values())
        for speaker, labels in speaker_map.items()
    }

    total_videos = sum(speaker_counts.values())
    target_test_videos = int(total_videos * test_ratio)

    # Sort by count descending for greedy assignment
    sorted_speakers = sorted(
        speaker_counts.keys(), key=lambda s: speaker_counts[s], reverse=True
    )
    rng.shuffle(sorted_speakers)  # Break ties randomly

    test_speakers: List[str] = []
    test_videos = 0

    for speaker in sorted_speakers:
        if test_videos < target_test_videos:
            test_speakers.append(speaker)
            test_videos += speaker_counts[speaker]

    train_speakers = [s for s in sorted_speakers if s not in set(test_speakers)]

    return train_speakers, test_speakers


def print_dataset_summary(
    videos: Dict[str, List[np.ndarray]],
    title: str = "DATASET SUMMARY",
) -> None:
    """Print a summary of the loaded dataset."""
    print(f"\n{'=' * 70}")
    print(title)
    print(f"{'=' * 70}")
    total_videos = 0
    total_frames = 0
    for label, vids in videos.items():
        n_videos = len(vids)
        n_frames = sum(len(v) for v in vids)
        total_videos += n_videos
        total_frames += n_frames
        if n_videos > 0:
            avg_len = n_frames / n_videos
            print(f"  {label}: {n_videos} videos, {n_frames} frames, avg {avg_len:.1f}")
        else:
            print(f"  {label}: 0 videos")
    print(f"  TOTAL: {total_videos} videos, {total_frames} frames")
    print(f"{'=' * 70}")
