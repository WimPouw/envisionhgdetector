"""Combine the npz files of all clips into one training dataset.

Run from the repository folder:
    python training/build_dataset.py INPUT_FOLDER data/world_landmarks_v2.npz

INPUT_FOLDER has a folder Gesture and a folder NoGesture with one npz file per clip, such as the
train folder made by corpus_creation_pipeline. Use a new version number in the file name when the
clips change.

With --clips-info, every clip also gets the annotated time, without the padding of the clips:
    python training/build_dataset.py INPUT_FOLDER data/world_landmarks_v2.npz --clips-info CLIPS_INFO_FOLDER
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from envision_training.data import get_person
from tqdm import tqdm

from envisionhgdetector.features.landmarks import NUM_UPPER_BODY_LANDMARKS, WORLD_FEATURE_NAMES
from envisionhgdetector.state import LABELS

METADATA = ("video_name", "corpus", "speaker", "clip_id", "category", "subtype", "fps", "frame_width", "frame_height")
CLIPS_INFO_SUFFIX = "_clips_info.json"


def read_clips_info(folder: Path, padding: Optional[float]) -> Dict[str, Dict[str, float]]:
    """Return the annotated time of every clip in the clips info files of corpus_creation_pipeline.

    The keys are the clip file names without .npz, for example Ecolang_ad03_100_Gesture_Point. The
    values are annotated_start and annotated_end in seconds from the first frame of the clip,
    padding_estimated, and expected_duration, the length of the clip according to the file (None if
    it cannot be known).

    Files in the older format have no padded_start and padded_end, so the padding is estimated with
    the pipeline's rule and the given padding: the clip starts at max(0, start - padding) and ends at
    end + padding, unless the video ends sooner, which these files cannot tell. The annotated time
    only depends on the start, so it is exact; only expected_duration is unknown. The names of these
    files are printed.
    """
    times: Dict[str, Dict[str, float]] = {}
    old_files = []
    for path in sorted(folder.glob(f"*{CLIPS_INFO_SUFFIX}")):
        video = path.name.removesuffix(CLIPS_INFO_SUFFIX).replace("-", "_")  # clip names use _ where some file names use -
        for clip in json.loads(path.read_text()):
            if "padded_start" in clip:
                padded_start, expected_duration = clip["padded_start"], clip["padded_end"] - clip["padded_start"]
            else:
                if padding is None:
                    raise ValueError(f"{path.name} has no padded_start. Give --padding, the padding of the pipeline that made the clips.")
                padded_start, expected_duration = max(0.0, clip["start"] - padding), None
                if path.name not in old_files:
                    old_files.append(path.name)
            value = {
                "annotated_start": clip["start"] - padded_start,
                "annotated_end": clip["end"] - padded_start,
                "expected_duration": expected_duration,
                "padding_estimated": expected_duration is None,
            }
            # A clip without type (null: the corpus has no type field) is called None in the file name,
            # except ZHUBO gestures, which the pipeline names NA (zhubo.py). NA is also a real type in other corpora.
            types = [clip["type"]] if clip["type"] is not None else ["None", "NA"]
            for clip_type in types:
                name = f"{video}_{clip['id']}_{clip['label']}_{clip_type}"
                if name in times:
                    raise ValueError(f"The clip {name} is in the clips info twice.")
                times[name] = value
    if not times:
        raise FileNotFoundError(f"No *{CLIPS_INFO_SUFFIX} files found in {folder}.")
    if old_files:
        print(f"{len(old_files)} clips info files have no padded_start, so the padding of their clips is estimated "
              f"with {padding} s: {', '.join(old_files)}")
    return times


def add_annotated_time(names: List[str], metadata: List[Dict[str, Any]], times: Dict[str, Dict[str, float]]) -> None:
    """Add annotated_start and annotated_end to the metadata of every clip, and print clips whose length does not fit."""
    missing = [name for name in names if name not in times]
    if missing:
        raise ValueError(f"{len(missing)} clips are not in the clips info, for example {missing[:3]}.")
    differences, gesture_cut = [], []
    for name, meta in zip(names, metadata, strict=True):
        time = times[name]
        meta["annotated_start"], meta["annotated_end"] = time["annotated_start"], time["annotated_end"]
        meta["padding_estimated"] = time["padding_estimated"]
        frame = 1 / meta["fps"]
        duration = meta["n_frames"] * frame
        if time["expected_duration"] is not None:
            differences.append((duration - time["expected_duration"]) / frame)
        if time["annotated_end"] > duration + frame:
            gesture_cut.append(name)
    differences = np.abs(differences)
    print(f"  Clip length minus the length in the clips info, in frames: up to 1 frame for "
          f"{np.sum(differences <= 1)} of {len(differences)} clips, largest {differences.max(initial=0):.1f}")
    if gesture_cut:
        print(f"  Warning: {len(gesture_cut)} clips end before the annotated time does, for example {gesture_cut[:3]}")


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


def build_dataset(
    input_folder: Path, output_path: Path, n_workers: int, clips_info: Optional[Path] = None, padding: Optional[float] = None
) -> None:
    """Write the dataset that load_structured_dataset reads. With clips_info, see read_clips_info."""
    # the clips info folder may be next to the label folders
    labels = sorted(
        folder.name for folder in input_folder.iterdir()
        if folder.is_dir() and (clips_info is None or folder.resolve() != clips_info.resolve())
    )
    if labels != sorted(LABELS):
        raise ValueError(f"Expected the folders {sorted(LABELS)} in {input_folder}, found {labels}.")
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Use a new version number.")
    times = read_clips_info(clips_info, padding) if clips_info is not None else None

    dataset: Dict[str, Any] = {"feature_names": WORLD_FEATURE_NAMES}
    for label in labels:
        paths = sorted((input_folder / label).glob("*.npz"))  # sorted, so the same clips give the same dataset
        if not paths:
            raise FileNotFoundError(f"No npz files found in {input_folder / label}.")
        with Pool(n_workers) as pool:
            clips = list(tqdm(pool.imap(read_clip, paths, chunksize=16), total=len(paths), desc=label))

        metadata = [clip_metadata for _, clip_metadata in clips]
        if times is not None:
            add_annotated_time([path.stem for path in paths], metadata, times)

        landmarks = np.empty(len(clips), dtype=object)  # one array per clip, also if all have the same length
        for index, (clip_landmarks, _) in enumerate(clips):
            landmarks[index] = clip_landmarks
        dataset[f"{label}_landmarks"] = landmarks
        dataset[f"{label}_metadata"] = metadata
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
    parser.add_argument("--clips-info", type=Path, help="Folder with the clips info files of corpus_creation_pipeline, to add the annotated time")
    parser.add_argument("--padding", type=float, help="Padding in seconds of the pipeline, needed if some clips info files have no padded_start")
    args = parser.parse_args()
    build_dataset(args.input_folder, args.output_path, args.workers, args.clips_info, args.padding)


if __name__ == "__main__":
    main()
