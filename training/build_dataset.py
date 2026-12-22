"""Combine the npz files of all clips into one training dataset.

Run from the repository folder:
    python training/build_dataset.py INPUT_FOLDER data/world_landmarks_v2.npz

INPUT_FOLDER has a folder Gesture and a folder NoGesture with one npz file per clip, such as the
train folder made by corpus_creation_pipeline. Use a new version number in the file name when the
clips change.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from envision_training.data import get_person
from tqdm import tqdm

from envisionhgdetector.features.landmarks import NUM_UPPER_BODY_LANDMARKS, WORLD_FEATURE_NAMES
from envisionhgdetector.state import LABELS

METADATA = ("video_name", "corpus", "speaker", "clip_id", "category", "subtype", "fps", "frame_width", "frame_height")


def read_clip(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return the world landmarks of a clip, with shape (n_frames, 33, 4), and its metadata."""
    try:
        with np.load(path) as clip:
            landmarks = clip["world_body_landmarks"]
            metadata = {name: clip[name].item() for name in METADATA}
        metadata["n_frames"] = len(landmarks)
        get_person(metadata)  # raises an error if the corpus is unknown
    except Exception as e:
        raise ValueError(f"Could not read {path}: {e}") from e
    return landmarks, metadata


def build_dataset(input_folder: Path, output_path: Path, n_workers: int) -> None:
    """Write the dataset that load_structured_dataset reads."""
    labels = sorted(folder.name for folder in input_folder.iterdir() if folder.is_dir())
    if labels != sorted(LABELS):
        raise ValueError(f"Expected the folders {sorted(LABELS)} in {input_folder}, found {labels}.")
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Use a new version number.")

    dataset: Dict[str, Any] = {"feature_names": WORLD_FEATURE_NAMES}
    for label in labels:
        paths = sorted((input_folder / label).glob("*.npz"))  # sorted, so the same clips give the same dataset
        if not paths:
            raise FileNotFoundError(f"No npz files found in {input_folder / label}.")
        with Pool(n_workers) as pool:
            clips = list(tqdm(pool.imap(read_clip, paths, chunksize=16), total=len(paths), desc=label))

        landmarks = np.empty(len(clips), dtype=object)  # one array per clip, also if all have the same length
        for index, (clip_landmarks, _) in enumerate(clips):
            landmarks[index] = clip_landmarks
        dataset[f"{label}_landmarks"] = landmarks
        dataset[f"{label}_metadata"] = [metadata for _, metadata in clips]
        dataset[f"{label}_n_videos"] = len(clips)
        dataset[f"{label}_n_frames"] = sum(len(clip_landmarks) for clip_landmarks, _ in clips)
        dataset[f"{label}_n_landmarks"] = NUM_UPPER_BODY_LANDMARKS

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving dataset to {output_path}...")
    np.savez_compressed(output_path, **dataset)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Combine the npz files of all clips into one training dataset.")
    parser.add_argument("input_folder", type=Path, help="Folder with the folders Gesture and NoGesture")
    parser.add_argument("output_path", type=Path, help="The .npz file to write")
    parser.add_argument("--workers", type=int, default=4, help="Number of files to read at the same time (default: 4)")
    args = parser.parse_args()
    build_dataset(args.input_folder, args.output_path, args.workers)


if __name__ == "__main__":
    main()
