"""Render predicted labels on video frames."""
import cv2
import numpy as np
import pandas as pd
import warnings
from tqdm import tqdm
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from envisionhgdetector.config_schema import Thresholds
from envisionhgdetector.state import Labels, ModelNames, PredictionColumns, SegmentColumns, color_map
from envisionhgdetector.utils import find_videos, process_each_file, return_path
from .helpers import get_label_at_time, get_confidence_window, validate_prediction_times, fix_codex


# Name in the legend, column in the predictions and colour (BGR) of the lines in the confidence graph
SINGLE_MODEL_LINE = ("G", PredictionColumns.GESTURE_CONFIDENCE, (0, 204, 204))
COMBINED_LINES = (
    ("CNN", f"{ModelNames.CNN_B}_{PredictionColumns.GESTURE_CONFIDENCE}", (255, 160, 80)),  # blue
    ("LightGBM", f"{ModelNames.LIGHTGBM}_{PredictionColumns.GESTURE_CONFIDENCE}", (0, 140, 255)),  # orange
)
GraphLine = Tuple[str, np.ndarray, Tuple[int, int, int]]  # name, gesture probability of every frame, colour


def _get_graph_lines(predictions: pd.DataFrame) -> List[GraphLine]:
    """Return the line of the model, or one line per model for results of CombinedGestureDetector."""
    is_combined = all(column in predictions for _, column, _ in COMBINED_LINES)
    return [
        (name, predictions[column].to_numpy(dtype=float), color)
        for name, column, color in (COMBINED_LINES if is_combined else (SINGLE_MODEL_LINE,))
    ]


def label_video_batch(
    videos_input_folder: str | Path,
    output_folder: str | Path,
    plot_confidence: Optional[bool] = True, # predictions_df is required
    target_fps: Optional[float] = None,
    *,
    gesture_threshold: Optional[float] = None,
    window_duration: Optional[float] = None,
    video_extension: Optional[str] = ".mp4"
) -> Dict[str, Dict]:
    """Render the videos in a folder and its subfolders, using inference saved beneath the dataset output root.

    A failed video, e.g. one without saved inference, does not stop the others (see process_each_file).

    Returns:
        One dict per video name with "error": the reason if the video failed, else None
    """
    videos_input_folder = Path(videos_input_folder)
    output_folder = Path(output_folder)

    for folder in (videos_input_folder, output_folder):
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")

    def label(video_path: Path) -> Dict:
        print(f"Labeling video: {video_path.stem}")
        label_video(
            video_path,
            output_folder,
            plot_confidence=plot_confidence,
            target_fps=target_fps,
            gesture_threshold=gesture_threshold,
            window_duration=window_duration
        )
        return {}

    video_paths = find_videos(videos_input_folder, output_folder, f"*{video_extension}")
    results = process_each_file(video_paths, label, output_folder)
    return {path.stem: result for path, result in results.items()}

def label_video(
    video_path: str | Path,
    output_folder: str | Path,
    plot_confidence: Optional[bool] = True,
    target_fps: Optional[float] = None,
    *,
    gesture_threshold: Optional[float] = None,
    window_duration: Optional[float] = None
):
    """Render a video using inference files under output_folder/videos/<video stem>/.

    The video shows the label, the time and a graph of the gesture probability. For results of
    CombinedGestureDetector, the label is the combined one, and the graph has one line per model.

    Raises an error if the video or a file it needs is missing, or if rendering fails. The saved
    predictions are only needed for plot_confidence.
    """
    video_path = Path(video_path)
    output_folder = Path(output_folder)
    video_name = video_path.stem

    segments_save_path = return_path("segments", output_folder, video_name, create_parents=False)
    predictions_save_path = return_path("predictions", output_folder, video_name, create_parents=False)
    labeled_video_path = return_path("labeled_video", output_folder, video_name, create_parents=False)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not segments_save_path.exists():
        raise FileNotFoundError(f"Segments file not found: {segments_save_path}. Run the detector on this video first.")
    if plot_confidence and not predictions_save_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_save_path}. It is needed for plot_confidence=True.")

    labeled_video_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df = pd.read_csv(predictions_save_path) if plot_confidence else None

    if gesture_threshold is None:
        gesture_threshold = Thresholds().gesture_threshold
    if window_duration is None:
        window_duration = 10.0  # Default window duration in seconds

    segments = pd.read_csv(segments_save_path)
    try:
        _render_labeled_video(
            video_path=video_path,
            output_path=labeled_video_path,
            segments=segments,
            predictions_df=predictions_df,
            gesture_threshold=gesture_threshold,
            window_duration=window_duration,
            target_fps=target_fps
        )
        fix_codex(labeled_video_path, labeled_video_path) # replace the video with a fixed codec version
    except Exception:
        labeled_video_path.unlink(missing_ok=True)  # Remove partially created video
        raise

def _render_labeled_video(
    video_path: Path,
    output_path: Path,
    segments: pd.DataFrame,
    predictions_df: pd.DataFrame,
    gesture_threshold: float,
    window_duration: float,
    target_fps: float,
) -> None:
    """
    Label a video with predicted gestures based on segments.
    Uses the input frame rate when target_fps is None.

    Segments has short detections removed, and nearby intervals merged. This is what is saved in elan format as well.
    """
    required_segments = {SegmentColumns.START_TIME, SegmentColumns.END_TIME, SegmentColumns.PREDICTION}
    missing = required_segments - set(segments.columns)
    if missing:
        raise ValueError(f"Segments are missing columns: {sorted(missing)}")
    segment_times = segments[[SegmentColumns.START_TIME, SegmentColumns.END_TIME]].to_numpy(dtype=float)
    if not np.isfinite(segment_times).all() or (segment_times < 0).any():
        raise ValueError("Segment times must be finite and nonnegative.")
    if (segment_times[:, 1] < segment_times[:, 0]).any():
        raise ValueError("Segment end times must not precede start times.")
    if segments[SegmentColumns.PREDICTION].isna().any():
        raise ValueError("Segment predictions must not be missing.")
    if not np.isfinite(window_duration) or window_duration <= 0:
        raise ValueError("window_duration must be finite and positive.")
    if target_fps is not None and (not np.isfinite(target_fps) or target_fps <= 0):
        raise ValueError("target_fps must be finite and positive.")
    if gesture_threshold is not None and (not np.isfinite(gesture_threshold) or not 0 <= gesture_threshold <= 1):
        raise ValueError("gesture_threshold must be finite and between 0 and 1.")

    has_predictions = predictions_df is not None and not predictions_df.empty
    if has_predictions:
        missing = {PredictionColumns.TIMESTAMP, PredictionColumns.GESTURE_CONFIDENCE} - set(predictions_df.columns)
        if missing:
            raise ValueError(f"Predictions are missing columns: {sorted(missing)}")
        times = validate_prediction_times(predictions_df[PredictionColumns.TIMESTAMP])
        graph_lines = _get_graph_lines(predictions_df)
        # NaN confidence values are allowed and skipped when drawing curves.
        if any(np.isinf(confidence).any() for _, confidence, _ in graph_lines):
            raise ValueError("Confidence values must not be infinite.")
        has_predictions = any(np.isfinite(confidence).sum() >= 2 for _, confidence, _ in graph_lines)
        if has_predictions:
            min_time, max_time = times.min(), times.max()
        else:
            warnings.warn("Skipping confidence graph: fewer than two usable samples.", UserWarning, stacklevel=2)

    cap = out = progress_bar = None
    # Open video
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        input_fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(input_fps) or input_fps <= 0:
            raise ValueError("Input video FPS must be finite and positive.")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or total_frames <= 0:
            raise ValueError("Input video must have positive dimensions and frame count.")
        video_duration = total_frames / input_fps

        output_fps = input_fps if target_fps is None else target_fps
        output_frames = total_frames if target_fps is None else int(video_duration * output_fps)
        
        # Create VideoWriter object at the selected FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, output_fps, (width, height))
        if not out.isOpened():
            raise ValueError(f"Could not open video writer: {output_path}")
        graph_width = max(1, int(width * 0.3))
        graph_height = max(1, int(height * 0.2))
        graph_layout = (width - graph_width - 10, 10, graph_width, graph_height)
            
        progress_bar = tqdm(total=output_frames, desc="Labeling video", unit="frames")
        for output_frame_idx in range(output_frames):
            # Calculate which input frame to read
            output_time = output_frame_idx / output_fps
            input_frame_idx = int(output_time * input_fps)
            
            # Ensure we don't exceed video bounds
            if input_frame_idx >= total_frames:
                break
                
            # Seek to the correct frame
            if target_fps is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, input_frame_idx)
            # otherwise read sequentially, which is faster and more efficient
            
            ret, frame = cap.read()
            if not ret:
                break

            # Add text label to frame
            current_label = get_label_at_time(output_time, segments)
            cv2.putText(
                frame, 
                current_label, 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                color_map.get(current_label, (255, 255, 255)), 
                2
            )
            
            # Add the time, to find this moment in the result files or in ELAN
            cv2.putText(frame, f"Time: {output_time:.2f}s", (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Add moving window confidence graph if predictions are available
            if has_predictions:
                frame = _draw_confidence_graph(
                    frame, graph_layout, min_time, max_time,
                    times, output_time, window_duration,
                    graph_lines, gesture_threshold
                )

            out.write(frame)
            progress_bar.update(1)
    finally:
        if progress_bar is not None:
            progress_bar.close()
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()
    
    print(f"Video labeled at {output_fps}fps saved to {output_path}")

def _draw_confidence_graph(frame, graph_layout, min_time, max_time, times, output_time, window_duration, graph_lines, gesture_threshold):
    # Fixed y-axis parameters for absolute scale
    y_min = 0.0
    y_max = 1.0
    graph_pos_x, graph_pos_y, graph_width, graph_height = graph_layout
    
    # Draw background with semi-transparency
    overlay = frame.copy()
    cv2.rectangle(overlay, 
    (graph_pos_x - 35, graph_pos_y - 5), 
    (graph_pos_x + graph_width + 5, graph_pos_y + graph_height + 25), 
    (0, 0, 0), 
    -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    window_start, window_end = get_confidence_window(
        output_time, min_time, max_time, window_duration
    )
    
    # Add title with timestamp info
    cv2.putText(
        frame,
        f"Confidence: {window_start:.1f}s - {window_end:.1f}s",
        (graph_pos_x + 10, graph_pos_y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1
    )
    
    # Draw axes
    cv2.line(frame, 
            (graph_pos_x, graph_pos_y + graph_height), 
            (graph_pos_x + graph_width, graph_pos_y + graph_height), 
            (255, 255, 255), 1)  # X-axis
    cv2.line(frame, 
            (graph_pos_x, graph_pos_y), 
            (graph_pos_x, graph_pos_y + graph_height), 
            (255, 255, 255), 1)  # Y-axis
    
    # Add Y-axis ticks and grid lines
    tick_positions = [0.0, 0.25, 0.5, 0.75, 1.0]
    for tick in tick_positions:
        tick_y = graph_pos_y + graph_height - int(tick * graph_height)
        cv2.line(frame, 
                (graph_pos_x - 3, tick_y), 
                (graph_pos_x, tick_y), 
                (180, 180, 180), 1)
        cv2.putText(frame, f"{tick:.2f}",
                    (graph_pos_x - 32, tick_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
        cv2.line(frame, 
                (graph_pos_x, tick_y), 
                (graph_pos_x + graph_width, tick_y), 
                (50, 50, 50), 1, cv2.LINE_AA)
    
    # Draw threshold line
    if gesture_threshold is not None:
        frame = _draw_threshold_line(frame, graph_pos_x, graph_pos_y, graph_width, graph_height, gesture_threshold, color=(128, 150, 150), label="G")
    
    # Find indices within the time window
    mask = (times >= window_start) & (times <= window_end)
    if np.any(mask):
        window_times = times[mask]
        # Plot confidence lines
        for _, confidence, color in graph_lines:
            frame = _draw_confidence_line(frame, confidence, window_times, window_start, window_duration, graph_pos_x, graph_pos_y, graph_width, graph_height, y_min, y_max, mask, color=color)
    
    # Add current time indicator
    x_current = graph_pos_x + int(((output_time - window_start) / window_duration) * graph_width)
    if graph_pos_x <= x_current <= graph_pos_x + graph_width:
        cv2.line(frame, 
                (x_current, graph_pos_y), 
                (x_current, graph_pos_y + graph_height), 
                (255, 255, 100), 2)
    
    # Add legend
    legend_y = graph_pos_y + graph_height + 15
    legend_x = graph_pos_x + 5
    for name, _, color in graph_lines:
        cv2.putText(frame, name, (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        legend_x += cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] + 10

    return frame

def _draw_threshold_line(frame, graph_pos_x, graph_pos_y, graph_width, graph_height, threshold, color, label):
    
    y = graph_pos_y + graph_height - int(threshold * graph_height)
    for x in range(graph_pos_x, graph_pos_x + graph_width, 8):
        cv2.line(frame, (x, y), (x+4, y), color, 1)

    # Write the value below the graph, on the right of the legend row
    text = f"{label}:{threshold:.2f}"
    text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0][0]
    cv2.putText(frame, text,
                (graph_pos_x + graph_width - text_width, graph_pos_y + graph_height + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return frame
    
def _draw_confidence_line(frame, confidence, window_times, window_start, window_duration, graph_pos_x, graph_pos_y, graph_width, graph_height, y_min, y_max, mask, color):
    window_confidence = confidence[mask]
    prev_point = None
    
    for i, (t, conf) in enumerate(zip(window_times, window_confidence)):
        if conf is None or not np.isfinite(conf):
            prev_point = None # break curve on NaN or non-finite values
            continue
        x = graph_pos_x + int(((t - window_start) / window_duration) * graph_width)
        conf_clamped = max(min(conf, y_max), y_min)
        y = graph_pos_y + graph_height - int((conf_clamped - y_min) / (y_max - y_min) * graph_height)
        
        if prev_point:
            cv2.line(frame, prev_point, (x, y), color, 1, cv2.LINE_AA)
        prev_point = (x, y)
    return frame
