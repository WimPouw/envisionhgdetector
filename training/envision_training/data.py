"""Loading the training clips, and splitting them so that no person is in both training and validation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

import numpy as np

from envisionhgdetector.config_schema import DataConfig
from envisionhgdetector.features.landmarks import to_landmark_frames
from envisionhgdetector.features.windowing import get_frame_step

# The corpora whose speaker names are known, see get_person
CORPORA = ("Ecolang", "GESRES", "Multisimo", "SAGA", "SAGAplus", "TedM3D", "ZHUBO")
# All clips of these corpora show one person. They are always used for training, never for validation or testing
ONE_PERSON_CORPORA = ("ZHUBO",)


@dataclass
class Clips:
    """Clips per label, in the order of the dataset."""

    frames: Dict[str, List[np.ndarray]]  # landmark frames of every clip
    corpora: Dict[str, List[str]]  # corpus of every clip
    annotated: Dict[str, List[Optional[np.ndarray]]]  # every clip: see get_annotated_frames


class Person(NamedTuple):
    """Someone in the training data. Splits keep all clips of a person together."""

    corpus: str  # a person in both SAGA and SAGAplus has SAGA
    name: str


def normalize_path(path_str: str) -> Path:
    """Normalize a path string to a Path object, handling Windows paths on Linux.
    Handles both / and \\ separators, and resolves to an absolute path."""
    return Path(PureWindowsPath(path_str).as_posix()).resolve()


def load_structured_dataset(config: DataConfig, target_fps: Optional[float]) -> Dict[str, Any]:
    """Load the training clips, with the frames and values a model gets at inference.

    Every clip keeps the 23 upper-body landmarks (92 values per frame). Frames are skipped as at
    inference, see get_frame_step, so a window covers the same time in both. NaN becomes 0.

    Args:
        config: The data section of the config file. class_labels must be exactly the labels in the file.
        target_fps: features.target_fps of the config file

    Returns:
        '<label>_landmarks', '<label>_metadata' and '<label>_annotated' for every label: one array of
        shape (n_frames, 92), one dict and one result of get_annotated_frames per clip. The metadata is
        not changed, so fps is still that of the original clip.
    """
    npz_path = normalize_path(config.npz_path)
    print(f"Resolved path: {npz_path}")
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_path}")

    dataset: Dict[str, Any] = {}
    with np.load(npz_path, allow_pickle=True) as data:  # can run hidden code: only open files you trust
        labels_in_file = sorted(key.removesuffix("_metadata") for key in data.files if key.endswith("_metadata"))
        if labels_in_file != sorted(config.class_labels):
            raise ValueError(
                f"The labels in {npz_path} are {labels_in_file}, but class_labels in the config "
                f"are {sorted(config.class_labels)}."
            )
        for label in config.class_labels:
            metadata = list(data[f"{label}_metadata"])
            videos, annotated = [], []
            for index, (landmarks, meta) in enumerate(zip(data[f"{label}_landmarks"], metadata, strict=True)):
                needs_fps = target_fps is not None or "annotated_start" in meta
                if needs_fps and "fps" not in meta:
                    raise ValueError(f"{label} clip {index} has no fps, which is needed for target_fps and the annotated time.")
                frame_step = get_frame_step(meta["fps"], target_fps) if needs_fps else 1
                landmarks = landmarks[::frame_step]
                # TODO NaN becomes 0 here, but inference leaves out frames without a person
                videos.append(np.nan_to_num(to_landmark_frames(landmarks), nan=0.0, posinf=0.0, neginf=0.0))
                annotated.append(get_annotated_frames(meta, len(landmarks), frame_step))
            dataset[f"{label}_landmarks"] = videos
            dataset[f"{label}_metadata"] = metadata
            dataset[f"{label}_annotated"] = annotated
    return dataset


def get_annotated_frames(meta: Dict[str, Any], n_frames: int, frame_step: int) -> Optional[np.ndarray]:
    """Return for every frame of a clip if it is inside the annotated time, or None if the clip has no annotated time.

    Frame k (after skipping frames) is at k * frame_step / fps seconds from the first frame of the
    clip. It is inside if annotated_start <= that time <= annotated_end. The fps of the metadata is
    used, which some clips have rounded down (29.97 saved as 29, see POSSIBLE_BUGS.md item 9 in
    corpus_creation_pipeline): for them, the time of a frame is too late by about 3%, so the
    annotated time starts and ends about 1 frame per second too early.
    """
    if "annotated_start" not in meta:
        return None
    times = np.arange(n_frames) * frame_step / meta["fps"]
    return (times >= meta["annotated_start"]) & (times <= meta["annotated_end"])


def windows_inside(annotated: np.ndarray, window_length: int, stride: int, deciding_frame: int) -> np.ndarray:
    """Return for every window of a clip if its deciding frame is inside the annotated time.

    The windows start at frames 0, stride, 2 * stride, ..., as in create_windows and the feature
    sets. deciding_frame is the position in the window of the frame that decides, e.g. window_length - 1.
    """
    starts = np.arange(0, len(annotated) - window_length + 1, stride)
    return annotated[starts + deciding_frame]


def get_person(meta: Dict[str, Any]) -> Person:
    """Return the person in a clip. The corpora sometimes have one person under several speaker names.

    To use a new corpus, check if its speaker names do this too, add a rule here if so, and add it to CORPORA.
    """
    corpus, speaker = meta["corpus"], meta["speaker"]
    if corpus not in CORPORA:
        raise ValueError(f"Unknown corpus {corpus!r}, expected one of {CORPORA}. See get_person for adding one.")
    if corpus in ONE_PERSON_CORPORA:
        return Person(corpus, "all")
    if corpus == "SAGAplus":  # films the people of SAGA from another angle: V9K2 is V9 in SAGA
        return Person("SAGA", speaker.removesuffix("K2"))
    if corpus == "GESRES":  # one video is split into two views
        return Person(corpus, speaker.removesuffix("_front").removesuffix("_side"))
    # TODO check if a Multisimo moderator, e.g. M001 in S02_M001 and S03_M001, is the same person in all sessions.
    # For now they count as different people
    return Person(corpus, speaker)


def get_speaker_video_map(
    dataset: Dict[str, Any],
    labels: Tuple[str, ...],
    min_length: int,
) -> Dict[Person, Dict[str, List[int]]]:
    """Build person → label → video indices mapping.

    Args:
        dataset: Output of load_structured_dataset().
        labels: Class labels to include.
        min_length: Minimum video length (frames) to include.

    Returns:
        Nested dict: person → label → [video_indices].
    """
    speaker_map: Dict[Person, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for label in labels:
        for idx, (video, meta) in enumerate(zip(dataset[f"{label}_landmarks"], dataset[f"{label}_metadata"])):
            if len(video) < min_length:
                continue

            speaker_map[get_person(meta)][label].append(idx)

    return dict(speaker_map)


def create_speaker_folds(
    speaker_map: Dict[Person, Dict[str, List[int]]],
    n_folds: int,
) -> List[Tuple[List[Person], List[Person]]]:
    """Create speaker-independent folds for cross-validation.

    Every person is in the validation part of one fold, except those of ONE_PERSON_CORPORA, who are
    in the training part of every fold. Attempts to balance the number of videos across folds.

    Args:
        speaker_map: Output of get_speaker_video_map().
        n_folds: Number of CV folds.

    Returns:
        (train_speakers, val_speakers) for every fold.
    """
    # Count total videos per speaker
    speaker_counts = {
        speaker: sum(len(indices) for indices in labels.values())
        for speaker, labels in speaker_map.items()
        if speaker.corpus not in ONE_PERSON_CORPORA
    }
    if len(speaker_counts) < n_folds:
        raise ValueError(f"{n_folds} folds need at least {n_folds} people for validation, found {len(speaker_counts)}.")

    # Sort by count (descending) for greedy balancing
    sorted_speakers = sorted(
        speaker_counts.keys(), key=lambda s: speaker_counts[s], reverse=True
    )

    # Greedy assignment: put each speaker in the fold with fewest videos
    val_folds: List[List[Person]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds

    for speaker in sorted_speakers:
        smallest_fold = int(np.argmin(fold_sizes))
        val_folds[smallest_fold].append(speaker)
        fold_sizes[smallest_fold] += speaker_counts[speaker]

    return [([speaker for speaker in speaker_map if speaker not in val], val) for val in val_folds]


def extract_videos_for_speakers(
    dataset: Dict[str, Any],
    speakers: Iterable[Person],
    labels: Tuple[str, ...],
    min_length: int,
) -> Clips:
    """Return the clips of some people.

    Args:
        dataset: Output of load_structured_dataset().
        speakers: People to include.
        labels: Class labels to include.
        min_length: Minimum video length (frames) to include.
    """
    speaker_map = get_speaker_video_map(dataset, labels, min_length)
    speakers = set(speakers) & set(speaker_map)  # someone may have only clips that are too short
    clips = Clips({}, {}, {})
    for label in labels:
        # in the order of the dataset, not of the speakers
        indices = sorted(idx for speaker in speakers for idx in speaker_map[speaker][label])
        clips.frames[label] = [dataset[f"{label}_landmarks"][idx] for idx in indices]
        clips.corpora[label] = [dataset[f"{label}_metadata"][idx]["corpus"] for idx in indices]
        clips.annotated[label] = [dataset[f"{label}_annotated"][idx] for idx in indices]
    return clips


def extract_all_videos(
    dataset: Dict[str, Any],
    labels: Tuple[str, ...],
    min_length: int,
) -> Clips:
    """Extract ALL videos from dataset (no speaker split).

    Used for final model training on all data.
    """
    return extract_videos_for_speakers(dataset, get_speaker_video_map(dataset, labels, min_length), labels, min_length)


def greedy_split_speakers(
    speaker_label_files: Dict[Person, Dict[str, list]],
    train_ratio: float,
) -> Tuple[Dict[Person, Dict[str, list]], Dict[Person, Dict[str, list]]]:
    """Split the speakers of one corpus into training and test, with about train_ratio of the videos of every label.

    Copied from train_test_split/split_pipeline.py in corpus_creation_pipeline, which made the
    training and test set. The result is always the same for the same videos.
    """
    label_totals: Dict[str, int] = defaultdict(int)
    for label_files in speaker_label_files.values():
        for label, files in label_files.items():
            label_totals[label] += len(files)
    label_targets = {label: total * train_ratio for label, total in label_totals.items()}

    # Speakers with the most videos first
    ordered = sorted(
        speaker_label_files.items(),
        key=lambda item: sum(len(files) for files in item[1].values()),
        reverse=True,
    )

    train_counts: Dict[str, int] = defaultdict(int)
    train, test = {}, {}
    for speaker, label_files in ordered:
        def deviation(to_train: bool) -> float:
            """Distance from the targets if this speaker goes to training, or not."""
            return sum(
                abs(train_counts[label] + (len(files) if to_train else 0) - label_targets[label])
                for label, files in label_files.items()
            )

        if deviation(to_train=True) <= deviation(to_train=False):
            train[speaker] = label_files
            for label, files in label_files.items():
                train_counts[label] += len(files)
        else:
            test[speaker] = label_files

    return train, test


def create_holdout_split(
    speaker_map: Dict[Person, Dict[str, List[int]]],
    test_ratio: float,
) -> Tuple[List[Person], List[Person]]:
    """Split speakers into train/test sets (speaker-independent), separately for every corpus.

    People of ONE_PERSON_CORPORA are always in the train set. A corpus with few people can have
    none in the test set.

    Args:
        speaker_map: Output of get_speaker_video_map().
        test_ratio: Fraction of videos to reserve for testing.

    Returns:
        Tuple of (train_speakers, test_speakers).
    """
    by_corpus: Dict[str, Dict[Person, Dict[str, List[int]]]] = defaultdict(dict)
    for speaker, label_indices in speaker_map.items():
        by_corpus[speaker.corpus][speaker] = label_indices

    train_speakers: List[Person] = []
    test_speakers: List[Person] = []
    for corpus, corpus_map in by_corpus.items():
        train_ratio = 1.0 if corpus in ONE_PERSON_CORPORA else 1 - test_ratio
        train, test = greedy_split_speakers(corpus_map, train_ratio)
        train_speakers.extend(train)
        test_speakers.extend(test)
    if not test_speakers:
        raise ValueError(f"No test set: there are too few people per corpus for test_ratio {test_ratio}.")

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
