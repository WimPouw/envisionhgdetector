# Standard library imports
import os
import time
import cv2
import numpy as np
import pandas as pd
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, Literal, Sequence
from tqdm import tqdm
from .state import DIRS, Labels, SegmentColumns, PredictionColumns

def filter_video_paths(
    video_paths: list[Path],
    video_scope: Literal["full", "segments"],
) -> list[Path]:
    """Select videos by exact segment folder name in their parent paths.

    Includes all ancestors, so a search rooted inside a segments folder works.
    The video filename itself is not used to determine its scope.
    """
    if video_scope not in ("full", "segments"):
        raise ValueError("video_scope must be 'full' or 'segments'")

    return [
        path
        for path in video_paths
        if (DIRS.SEGMENTS in path.absolute().parent.parts)
        == (video_scope == "segments")
    ]

def filter_segment_source_paths(video_paths: list[Path]) -> list[Path]:
    """Select source clips named after their segment folder, excluding retracked videos."""
    return [
        path for path in filter_video_paths(video_paths, "segments")
        if path.stem == path.parent.name
    ]

def _gesture_runs(labels: Sequence[str]) -> list[tuple[int, int]]:
    """Return the first and last position of every run of consecutive Gesture labels."""
    is_gesture = np.asarray(labels) == Labels.GESTURE
    changes = np.diff(is_gesture.astype(int), prepend=0, append=0)
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1))

def postprocess_labels(
    labels: Sequence[str], timestamps: Sequence[float], min_gap_s: float, min_length_s: float
) -> np.ndarray:
    """Join gestures that are close together, then remove short ones.

    Args:
        labels: One label per frame
        timestamps: Time of each frame in seconds
        min_gap_s: Gestures are joined if the time between the last frame of one and the first
            frame of the next is at most this long
        min_length_s: Gestures are removed if the time between their first and last frame is
            shorter than this. A gesture of one frame has length 0.
    """
    timestamps = np.asarray(timestamps)
    joined = []
    for start, end in _gesture_runs(labels):
        if joined and timestamps[start] - timestamps[joined[-1][1]] <= min_gap_s:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))

    result = np.full(len(timestamps), Labels.NOGESTURE, dtype=object)
    for start, end in joined:
        if timestamps[end] - timestamps[start] >= min_length_s:
            result[start:end + 1] = Labels.GESTURE
    return result

def postprocess_predictions(predictions: pd.DataFrame, min_gap_s: float, min_length_s: float) -> pd.DataFrame:
    """Apply postprocess_labels to a table of predictions (see create_predictions).

    prediction becomes the new label, and raw_prediction keeps the label of the model. Where they
    differ, confidence becomes the probability of the new label: low, or empty if the frame has no
    prediction.
    """
    predictions = predictions.copy()
    raw = predictions[PredictionColumns.PREDICTION]
    labels = postprocess_labels(raw, predictions[PredictionColumns.TIMESTAMP], min_gap_s, min_length_s)
    label_probability = predictions[PredictionColumns.GESTURE_CONFIDENCE].where(
        labels == Labels.GESTURE, predictions[PredictionColumns.NO_GESTURE_CONFIDENCE]
    )
    predictions[PredictionColumns.CONFIDENCE] = predictions[PredictionColumns.CONFIDENCE].where(raw == labels, label_probability)
    predictions[PredictionColumns.PREDICTION] = labels
    predictions.insert(predictions.columns.get_loc(PredictionColumns.PREDICTION) + 1, PredictionColumns.RAW_PREDICTION, raw)
    return predictions

def create_segments(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return one segment for every run of consecutive Gesture rows.

    Gestures are not joined or removed here: see postprocess_labels.

    Args:
        predictions: DataFrame with the columns prediction, timestamp and frame_index

    Returns:
        DataFrame with start and end time, start and end frame, segment_idx, prediction and
        duration. The end is the last Gesture frame, so a segment of one frame has duration 0.
    """
    missing = {PredictionColumns.PREDICTION, PredictionColumns.TIMESTAMP, PredictionColumns.FRAME_INDEX} - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing columns: {sorted(missing)}")
    runs = _gesture_runs(predictions[PredictionColumns.PREDICTION])
    if not runs:
        print("No gestures found.")
    times = predictions[PredictionColumns.TIMESTAMP].to_numpy()
    frames = predictions[PredictionColumns.FRAME_INDEX].to_numpy()
    return pd.DataFrame([
        {
            SegmentColumns.START_TIME: times[start],
            SegmentColumns.START_FRAME_IDX: frames[start],
            SegmentColumns.END_TIME: times[end],
            SegmentColumns.END_FRAME_IDX: frames[end],
            SegmentColumns.SEGMENT_IDX: index,
            SegmentColumns.PREDICTION: Labels.GESTURE,
            SegmentColumns.DURATION: times[end] - times[start],
        }
        for index, (start, end) in enumerate(runs, start=1)
    ], columns=[
        SegmentColumns.START_TIME, SegmentColumns.START_FRAME_IDX, SegmentColumns.END_TIME,
        SegmentColumns.END_FRAME_IDX, SegmentColumns.SEGMENT_IDX, SegmentColumns.PREDICTION, SegmentColumns.DURATION,
    ])

def find_videos(input_folder: Path, output_folder: Path, video_pattern: str) -> list[Path]:
    """Return the videos in input_folder and its subfolders, sorted.

    Leaves out hidden files, e.g. "._video.mp4" from macOS, and the videos that this package made in
    output_folder, in case it is inside input_folder.
    """
    results_folder = (output_folder / DIRS.VIDEOS).absolute()

    def is_result(path: Path) -> bool:
        path = path.absolute()
        if results_folder not in path.parents:
            return False
        folders = path.relative_to(results_folder).parts[:-1]  # e.g. (video name, "postprocessing")
        return len(folders) >= 2 and folders[1] in (DIRS.INFERENCE, DIRS.POSTPROCESSING)

    return [
        path for path in sorted(input_folder.rglob(video_pattern))
        if path.is_file() and not path.name.startswith(".") and not is_result(path)
    ]

def return_path(output_type: str, output_folder: str | Path, video_name: str | None = None, *, create_parents: bool = True, **kwargs) -> Path | None:
    '''
    Args:
        output_type (str): Inference files ("features", "segments", "elan", "predictions"),
            rendered videos ("labeled_video", "grid_video", "grid_gif"), retracking outputs
            ("retracked_video", "world_landmarks", "world_visibility_scores",
            "image_landmarks", "image_visibility_scores"), or segment outputs
            ("segment_videos", "segment_features"), analysis files
            ("dtw_distances", "kinematic_features", "gesture_visualization"),
            or directories ("videos_folder", "video_folder", "analysis_folder").
        output_folder: Dataset output root containing videos/ and analysis/.
        video_name: Video stem, required only for per-video outputs.
        create_parents (bool): Create output directories. Use False for input lookups.
        **kwargs: Additional keyword arguments for segment videos.
    **kwargs:
        model_name (str): Optional model suffix for "features", "segments" and "segment_features".
        segment_video_path (str | Path): Source clip path when locating segment
            retracking outputs. Outputs are placed beside this clip.
        segment_idx (int): Index of the segment (required for "segment_videos").
        prediction (str): Prediction label for the segment (required for "segment_videos").
        start_time (float): Start time of the segment in seconds (required for "segment_videos").
        end_time (float): End time of the segment in seconds (required for "segment_videos").
    Returns:
        Path | None: Resolved file/directory path; None for unknown output types.
    '''
    output_folder = Path(output_folder)
    analysis_types = {"dtw_distances", "kinematic_features", "gesture_visualization"}
    if output_type in analysis_types or output_type == "analysis_folder":
        folder = output_folder / DIRS.ANALYSIS
        extension = ".npy" if output_type == "dtw_distances" else ".csv"
        target = folder if output_type == "analysis_folder" else folder / f"{output_type}{extension}"
        if create_parents:
            (target if output_type == "analysis_folder" else target.parent).mkdir(parents=True, exist_ok=True)
        return target
    if output_type == "videos_folder":
        folder = output_folder / DIRS.VIDEOS
        if create_parents:
            folder.mkdir(parents=True, exist_ok=True)
        return folder
    
    if not video_name:
        raise ValueError(f"video_name is required for {output_type!r}")
    video_output_folder = output_folder / DIRS.VIDEOS / video_name
    if output_type == "video_folder":
        if create_parents:
            video_output_folder.mkdir(parents=True, exist_ok=True)
        return video_output_folder
    if output_type in ("features", "segments", "predictions", "elan"):
        video_output_folder = video_output_folder / DIRS.INFERENCE
    elif output_type in ("labeled_video", "grid_video", "grid_gif"):
        video_output_folder = video_output_folder / DIRS.POSTPROCESSING
    elif output_type in (
        "retracked_video", "world_landmarks", "world_visibility_scores",
        "image_landmarks", "image_visibility_scores",
    ):
        segment_video_path = kwargs.get("segment_video_path")
        if segment_video_path is not None:
            video_output_folder = Path(segment_video_path).parent
        else:
            video_output_folder = video_output_folder / DIRS.POSTPROCESSING / DIRS.RETRACKED

    match output_type:
        case "features":
            model_suffix = f"_{kwargs['model_name']}" if kwargs.get("model_name") else ""
            return_name = f"{video_name}{model_suffix}_features.npy"
        case "segments":
            model_suffix = f"_{kwargs['model_name']}" if kwargs.get("model_name") else ""
            return_name = f"{video_name}{model_suffix}_segments.csv"
        case "labeled_video":
            return_name = f"{video_name}_labeled.mp4"
        case "grid_video":
            return_name = f"{video_name}_grid.mp4"
        case "grid_gif":
            return_name = f"{video_name}_grid.gif"
        case "elan":
            return_name = f"{video_name}_elan.eaf"
        case "predictions":
            return_name = f"{video_name}_predictions.csv"
        case "retracked_video":
            return_name = f"{video_name}_tracked.mp4"
        case "world_landmarks":
            return_name = f"{video_name}_world_landmarks.npy"
        case "world_visibility_scores":
            return_name = f"{video_name}_world_visibility_scores.npy"
        case "image_landmarks":
            return_name = f"{video_name}_image_landmarks.npy"
        case "image_visibility_scores":
            return_name = f"{video_name}_image_visibility_scores.npy"
        case "segment_videos":
            try:
                segment_idx = kwargs['segment_idx']
                prediction = kwargs['prediction']
                start_time = kwargs['start_time']
                end_time = kwargs['end_time']
                segment_name = f"{video_name}_segment_{segment_idx}_{prediction}_{start_time:.2f}_{end_time:.2f}"
                return_name = Path(DIRS.POSTPROCESSING) / DIRS.SEGMENTS / segment_name / f"{segment_name}.mp4"

            except KeyError as e:
                print(f"Error: Missing required keyword argument {e}")
                return None
        case "segment_features":
            try:
                segment_idx = kwargs['segment_idx']
                prediction = kwargs['prediction']
                start_time = kwargs['start_time']
                end_time = kwargs['end_time']
                segment_name = f"{video_name}_segment_{segment_idx}_{prediction}_{start_time:.2f}_{end_time:.2f}"
                model_suffix = f"_{kwargs['model_name']}" if kwargs.get("model_name") else ""
                return_name = Path(DIRS.POSTPROCESSING) / DIRS.SEGMENTS / segment_name / f"{segment_name}{model_suffix}_features.npy"

            except KeyError as e:
                print(f"Error: Missing required keyword argument {e}")
                return None
        case _:
            print(f"Unknown type: {output_type}. Returning output folder path.")
            return None

    return_path = video_output_folder / return_name
    if create_parents:
        return_path.parent.mkdir(parents=True, exist_ok=True)
    return return_path

@contextmanager
def open_video(video_path: str | Path):
    """Open a video file, raise if it cannot be opened, and always release it."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        yield cap
    finally:
        cap.release()

def get_video_fps(video_path: str | Path) -> float:
    """Return the exact frame rate, e.g. 29.97, or raise if the file does not state one."""
    with open_video(video_path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError(f"Video has no valid frame rate: {video_path}")
    return fps

def check_enough_frames(n_frames: int, window_length: int) -> None:
    """Raise if a video is too short for one window.

    n_frames counts all frames given to the model, with or without a person. Enough frames, but too
    few that show a person, is not an error: every frame is then NoGesture.
    """
    if n_frames < window_length:
        raise ValueError(f"Too short: {n_frames} usable frames, but the model needs at least {window_length}.")

def create_predictions(
    n_frames: int,
    fps: float,
    frame_step: int,
    frame_indices: Sequence[int],
    labels: Sequence[str],
    gesture_probabilities: Sequence[float],
) -> pd.DataFrame:
    """Return the predictions of a video, with one row per video frame. All models use this format.

    Args:
        n_frames: Number of frames of the video
        fps: Frame rate of the video
        frame_step: The model used every frame_step-th frame. The frames it skipped get the result
            of the last frame before them that it looked at.
        frame_indices: Positions in the video of the frames that have a result
        labels: Label of these frames
        gesture_probabilities: Gesture probability of these frames, NaN if there is none

    A frame without a result, e.g. because no person was found, is NoGesture, with empty
    confidence values and prediction_available = False. confidence is the probability of the label.
    """
    if not fps > 0:
        raise ValueError(f"fps must be greater than zero, got {fps}.")
    frame_index = np.arange(n_frames, dtype=np.int64)
    used_frames = frame_index // frame_step * frame_step
    labels = pd.Series(labels, index=frame_indices, dtype=object).reindex(used_frames).to_numpy()
    gesture = pd.Series(gesture_probabilities, index=frame_indices, dtype=float).reindex(used_frames).to_numpy()
    available = ~np.isnan(gesture)
    labels = np.where(available, labels, Labels.NOGESTURE)
    return pd.DataFrame({
        PredictionColumns.FRAME_INDEX: frame_index,
        PredictionColumns.TIMESTAMP: frame_index / fps,
        PredictionColumns.PREDICTION: labels,
        PredictionColumns.CONFIDENCE: np.where(labels == Labels.GESTURE, gesture, 1 - gesture),
        PredictionColumns.GESTURE_CONFIDENCE: gesture,
        PredictionColumns.NO_GESTURE_CONFIDENCE: 1 - gesture,
        PredictionColumns.PREDICTION_AVAILABLE: available,
    })

def create_features_per_frame(
    features: Sequence[Sequence[float]], frame_indices: Sequence[int], n_frames: int, n_features: int
) -> np.ndarray:
    """Return the features with one row per video frame, so row 100 is frame 100.

    Args:
        features: One row per frame that has features
        frame_indices: Positions in the video of these frames
        n_frames: Number of frames of the video
        n_features: Number of features per frame

    A frame without features is NaN, ex: no person was found, or the model skipped the frame.
    """
    features_per_frame = np.full((n_frames, n_features), np.nan)
    if len(features) > 0:
        features_per_frame[frame_indices] = features
    return features_per_frame

def process_each_file(paths: Iterable[Path], process_file: Callable[[Path], Dict], output_folder: Path) -> Dict[Path, Dict]:
    """Call process_file for every file. A failed file does not stop the others.

    Every run writes its own log file in output_folder, named after its start time, e.g.
    2026-12-17_19-12-46.log, with one line per file. An error is printed and logged as soon as
    it happens, and all failed files are listed again at the end.

    Returns:
        The result of process_file per path, plus "error": the reason if the file failed, else None
    """
    log_path = output_folder / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.log"

    def log(level: str, message: str) -> None:
        with open(log_path, "a", encoding="utf-8") as log_file:  # written at once, also if the run is stopped
            log_file.write(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z} | {level} | {message}\n")

    results = {}
    for path in paths:
        try:
            results[path] = {"error": None, **process_file(path)}
            log("INFO", f"{path} | done")
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            results[path] = {"error": error}
            tqdm.write(f"ERROR: {path.name} failed: {error}")  # does not break a progress bar
            log("ERROR", f"{path} | {error}")

    if not results:
        print("No files found.")
    failed = {path: result["error"] for path, result in results.items() if result["error"]}
    if failed:
        print(f"{len(failed)} of {len(results)} files failed (see {log_path}):")
        for path, error in failed.items():
            print(f"  {path}: {error}")
    return results

def create_elan_file(
    video_path: str | Path, 
    output_path: str | Path, 
    segments_df: pd.DataFrame, 
) -> None:
    """
    Create ELAN file from segments DataFrame.
    
    Supports combined model output by creating separate tiers for each model
    when a 'model' column is present (ex: CNN, LightGBM).
    
    Args:
        video_path: Path to the source video file
        output_path: Path to save the ELAN file
        segments_df: DataFrame containing segments with columns: start_time, end_time, label
                    Optional 'model' column for combined model (values: 'CNN', 'LightGBM')
    """
    # Check if this is combined model output (has 'model' column)
    has_model_column = 'model' in segments_df.columns
    
    if has_model_column:
        # Get unique models
        models = segments_df['model'].unique().tolist()
    else:
        models = [SegmentColumns.PREDICTION]  # Single tier for non-combined models
    
    # Create the basic ELAN file structure
    header = f'''<?xml version="1.0" encoding="UTF-8"?>
    <ANNOTATION_DOCUMENT AUTHOR="" DATE="{time.strftime('%Y-%m-%d-%H-%M-%S')}" FORMAT="3.0" VERSION="3.0"
        xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://www.mpi.nl/tools/elan/EAFv3.0.xsd">
        <HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">
            <MEDIA_DESCRIPTOR MEDIA_URL="file://{os.path.abspath(video_path)}"
                MIME_TYPE="video/mp4" RELATIVE_MEDIA_URL=""/>
            <PROPERTY NAME="lastUsedAnnotationId">0</PROPERTY>
        </HEADER>
        <TIME_ORDER>
    '''

    # Create time slots for ALL segments (across all tiers)
    time_slots = []
    time_slot_id = 1
    time_slot_refs = {}  # Store references: (start_ms, end_ms) -> (start_slot, end_slot)

    for _, segment in segments_df.iterrows():
        # Convert time to milliseconds
        start_ms = int(segment[SegmentColumns.START_TIME] * 1000)
        end_ms = int(segment[SegmentColumns.END_TIME] * 1000)

        # TODO - why would we see duplicate time slots? Shouldn't segments be unique? Check if this is necessary.
        # Only create new time slots if we haven't seen these times before
        if start_ms not in time_slot_refs:
            time_slots.append(f'        <TIME_SLOT TIME_SLOT_ID="ts{time_slot_id}" TIME_VALUE="{start_ms}"/>')
            time_slot_refs[start_ms] = f"ts{time_slot_id}"
            time_slot_id += 1
        
        if end_ms not in time_slot_refs:
            time_slots.append(f'        <TIME_SLOT TIME_SLOT_ID="ts{time_slot_id}" TIME_VALUE="{end_ms}"/>')
            time_slot_refs[end_ms] = f"ts{time_slot_id}"
            time_slot_id += 1

    # Sort time slots by time value for cleaner output
    time_slots_sorted = sorted(time_slots, key=lambda x: int(x.split('TIME_VALUE="')[1].split('"')[0]))
    
    # Add time slots to header
    header += '\n'.join(time_slots_sorted) + '\n    </TIME_ORDER>\n'

    # Create tiers for each model
    annotation_id = 1
    tiers_content = ""
    
    for model in models:
        # Filter segments for this model (or use all if no model column)
        if has_model_column:
            model_segments = segments_df[segments_df['model'] == model]
            tier_id = model  # Use model name as tier ID (e.g., "CNN", "LightGBM")
        else:
            model_segments = segments_df
            tier_id = SegmentColumns.PREDICTION 
        
        if model_segments.empty:
            continue
            
        # Start tier
        tiers_content += f'    <TIER DEFAULT_LOCALE="en" LINGUISTIC_TYPE_REF="default" TIER_ID="{tier_id}">\n'
        
        annotations = []
        for _, segment in model_segments.iterrows():
            start_ms = int(segment[SegmentColumns.START_TIME] * 1000)
            end_ms = int(segment[SegmentColumns.END_TIME] * 1000)
            start_slot = time_slot_refs[start_ms]
            end_slot = time_slot_refs[end_ms]
            
            annotation = f'''        <ANNOTATION>
            <ALIGNABLE_ANNOTATION ANNOTATION_ID="a{annotation_id}" TIME_SLOT_REF1="{start_slot}" TIME_SLOT_REF2="{end_slot}">
                <ANNOTATION_VALUE>{segment[SegmentColumns.PREDICTION]}</ANNOTATION_VALUE>
            </ALIGNABLE_ANNOTATION>
        </ANNOTATION>'''
            
            annotations.append(annotation)
            annotation_id += 1
        
        tiers_content += '\n'.join(annotations) + '\n    </TIER>\n'

    # Combine header and tiers
    header += tiers_content

    # Add linguistic type definitions
    footer = '''    <LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" LINGUISTIC_TYPE_ID="default" TIME_ALIGNABLE="true"/>
    <LOCALE LANGUAGE_CODE="en"/>
    <CONSTRAINT DESCRIPTION="Time subdivision of parent annotation's time interval, no time gaps allowed within this interval" STEREOTYPE="Time_Subdivision"/>
    <CONSTRAINT DESCRIPTION="Symbolic subdivision of a parent annotation. Annotations cannot be time-aligned" STEREOTYPE="Symbolic_Subdivision"/>
    <CONSTRAINT DESCRIPTION="1-1 association with a parent annotation" STEREOTYPE="Symbolic_Association"/>
    <CONSTRAINT DESCRIPTION="Time alignable annotations within the parent annotation's time interval, gaps are allowed" STEREOTYPE="Included_In"/>
</ANNOTATION_DOCUMENT>'''

    # Write the complete ELAN file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(header + footer)
    
    # Print info about tiers created
    if has_model_column:
        print(f"Created ELAN file with {len(models)} tiers: {', '.join(models)}")

def get_prediction(gesture_confidence: float, gesture_threshold: float) -> str:
    """Apply the gesture threshold to a gesture probability."""
    return Labels.GESTURE if gesture_confidence >= gesture_threshold else Labels.NOGESTURE
