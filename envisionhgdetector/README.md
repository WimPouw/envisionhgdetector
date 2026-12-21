# EnvisionHGDetector

Gesture detection package supporting CNN-B, LightGBM, realtime webcam detection, and combined CNN + LightGBM inference.

This guide covers installation, CLI usage, and the Python API for the current package layout.

## Install for use or development

### Use the published package

Use Python 3.10 and install the published package into your environment:

```bash
pip install envisionhgdetector
```

### Develop from source

From the repository root, create a Conda environment with Python 3.10 and install the local package in editable mode:

```bash
conda create -n envisionhg-dev python=3.10
conda activate envisionhg-dev
pip install -e .
```

The editable install uses `setup.py` and `requirements.txt` for dependencies. Edits to the Python source are then available in the environment without reinstalling the package. The [development guide](../DEVELOPMENT.md) also covers GPUs, Macs with an Apple chip, and the tests.

The package uses CPU TensorFlow and depends on MediaPipe, OpenCV, LightGBM, NumPy, and pandas.

## Quick Import Test

```bash
python -c "import envisionhgdetector; print('import ok')"
```

If this fails with a missing package such as `tensorflow` or `mediapipe`, activate the correct environment or install the missing dependency.

## Command-Line Interface

There are three commands:

```bash
envisionhgdetector detect my_videos results     # find gestures in videos
envisionhgdetector webcam                       # find gestures live
envisionhgdetector compare my_videos results    # compare the gestures that detect found
```

To see the options of a command, add `--help`:

```bash
envisionhgdetector detect --help
```

If the command is not found, use `python -m envisionhgdetector.use_cli` in place of `envisionhgdetector`.

`detect` and `webcam` use lower thresholds than the Python API: 0.2 for the gesture probability, 0.2 seconds for gaps and 0.3 seconds for the minimum length. Change them with `--gesture-threshold`, `--min-gap` and `--min-length`.

<details>
<summary><b>detect: find gestures in videos</b></summary>

The input is one video, or a folder with `.mp4` videos. Subfolders are included. The second folder is for the results (default: `output_detection`).

```bash
envisionhgdetector detect path/to/input.mp4 results --model lightgbm
envisionhgdetector detect path/to/videos results --model combined --label-video
```

- `--model` is `cnn_b` (default), `lightgbm` or `combined`, which uses the mean of both.
- `--label-video` also makes videos with the labels and a confidence graph.
- `--elan-only` writes the ELAN output without saving the other prediction artifacts.
- `--config path/to/config.yaml` supplies a custom model configuration.
- `--weights path/to/weights.h5` (CNN-B) or `.json`/`.pkl` (LightGBM) supplies custom model weights.

`--config` and `--weights` are for a single model. For combined, use the [Python class](#combined-detector).

</details>

<details>
<summary><b>webcam: find gestures live</b></summary>

Run the LightGBM realtime detector with the default camera. Press `Q` in the preview window to stop.

```bash
envisionhgdetector webcam
```

- `--duration 30` limits the session to 30 seconds.
- `--camera-index 1` uses another camera.
- `--output-folder path/to/folder` saves the session there (default: `output_realtime`).
- `--no-display` disables the OpenCV preview window.
- `--no-save-video` avoids saving the annotated webcam video.
- `--no-create-gesture-segments` skips the gesture segments and their files.

Every session gets its own folder `session_YYYYMMDD_HHMMSS/`. The files are listed under [Output Files](#output-files).

Show the results of the newest session, or of a specific one:

```bash
envisionhgdetector webcam --analyze
envisionhgdetector webcam --analyze output_realtime/session_20260923_120000
```

Check the installation without opening the webcam:

```bash
envisionhgdetector webcam --test
```

</details>

<details>
<summary><b>compare: compare the gestures</b></summary>

Run `detect` first, and use the same two folders:

```bash
envisionhgdetector compare path/to/videos results
```

This cuts every gesture out of the videos, tracks the body in each clip, and calculates the kinematic features and DTW distances. To explore the result, open the [dashboard](dashboard/README.md) and choose the results folder.

</details>

## Saved video results and postprocessing

Video results are grouped by source video and processing stage:

```text
data_folder/
  analysis/
    dtw_distances.npy
    kinematic_features.csv
    gesture_visualization.csv
  videos/
    video_name/
      inference/
        video_name_predictions.csv
        video_name_segments.csv
        video_name_features.npy
        video_name_elan.eaf
      postprocessing/
        video_name_labeled.mp4
        retracked/
          video_name_tracked.mp4
          video_name_world_landmarks.npy
          ...
        segments/
          segment_name/
            segment_name.mp4
            segment_name_features.npy
            segment_name_tracked.mp4
            segment_name_world_landmarks.npy
            segment_name_world_visibility_scores.npy
            segment_name_image_landmarks.npy
            segment_name_image_visibility_scores.npy
```

Files appear as their respective operations run. Combined inference also saves
model-specific segments and features inside `inference/`. Every folder run also
writes a log file in `data_folder/`, which lists the videos that failed. Outputs of
older versions are not moved automatically into this layout.

The results are saved under the file name of the video, so give every video a
different name, also in subfolders.

Cut full videos into segments, retrack the clips, then compare them:

```python
from pathlib import Path
from envisionhgdetector import PostProcessing

videos_folder = Path("path/to/videos")
data_folder = Path("path/to/data_folder")  # the output folder of the detector

post = PostProcessing(data_folder)
post.cut_by_segments_batch(videos_folder, video_scope="full")
post.extract_pose_from_videos_batch(video_scope="segments")
distances, names, features = post.compute_gesture_kinematics_dtw()
```

Without `videos_folder`, cutting uses labeled full videos already saved in the
results root's `videos/` folder, so create them first with `label_video_batch`. Segment discovery selects source clips and excludes their retracked
videos. DTW checks that every clip has world landmarks and a valid video frame
rate before computing features or distances; each clip's frame rate is used for
its kinematics.

DTW saves the binary matrix `dtw_distances.npy` and the table `kinematic_features.csv` under `data_folder/analysis/`.
`return_path` determines this location from the output root and `DIRS.ANALYSIS`;
no separate analysis directory is passed. The returned gesture names give the
row and column order of the distance matrix.

Both analysis CSVs use a single identifier column, `video_id`:
`kinematic_features.csv` contains `video_id` plus feature columns, and
`gesture_visualization.csv` contains `video_id,x,y`. Results of older versions, with
`gesture_id` / `gesture` columns or a `dtw_distances.csv`, must be made again. The order of
the matrix matches the rows of the feature CSV.

To explore the results, open the [dashboard](dashboard/README.md) and choose `data_folder`.

## Combined Detector

The combined detector is available as a Python class, and on the command line with `detect --model combined`.

```python
from envisionhgdetector import CombinedGestureDetector
from envisionhgdetector.config_schema import Thresholds


detector = CombinedGestureDetector(
    cnn_weight=0.5,   # how much each model counts
    lgbm_weight=0.5,
    thresholds=Thresholds(gesture_threshold=0.5),  # optional, used for everything
)

result = detector.process_video(
    video_path="path/to/input.mp4",
    output_folder="output_combined",
    stride=1,
)

print(result)
```

The combined detector:

- Runs CNN and LightGBM predictions.
- Aligns model results by `frame_index`.
- Calculates the weighted mean of the two gesture probabilities. From `gesture_threshold`, a frame counts as a gesture. If only one model has a result for a frame, that result is used.
- Joins short gaps, removes short gestures, and creates the combined segments.
- Saves prediction and segment CSV files. `gesture_confidence` is the mean. The results of each model are saved too, ex: `cnn_b_gesture_confidence`, `cnn_b_prediction` and `cnn_b_raw_prediction`.
- Saves the features of each model.
- Creates an ELAN annotation.

Use `process_folder` for all videos in a folder and its subfolders. Your own configs and model files can be given per model, ex: `cnn_config_path` and `cnn_weights_path`. The thresholds are the same for both models and the combined result.

For pre-extracted world landmarks:

```python
import numpy as np
from envisionhgdetector import CombinedGestureDetector
from envisionhgdetector.features.landmarks import to_landmark_frames


detector = CombinedGestureDetector()
data = np.load("path/to/landmarks.npz")
landmarks = to_landmark_frames(data["world_body_landmarks"])  # (frames, 33, 4) -> (frames, 92)

combined = detector.predict_labels_from_landmarks(
    landmarks_per_frame=landmarks,
    fps=25.0,  # frame rate of the video
    stride=1,
)

combined.to_csv("landmark_predictions.csv", index=False)
```

The landmark array is expected to have shape:

```text
(number_of_frames, 92)
```

These are x, y, z and visibility of the first 23 MediaPipe pose world landmarks. `GestureDetector` has the same function.

## Direct Python API

### Single model

```python
from envisionhgdetector import GestureDetector


detector = GestureDetector(model_type="cnn_b")
predictions, stats, segments, features, timestamps = detector.predict_video(
    "path/to/input.mp4",
    stride=1,
)
```

Use `model_type="lightgbm"` for LightGBM. `features` has one row per video frame, like `predictions`, with `NaN` for frames without features. `predict_video` does not save anything. Use `process_video` to save the results of one video, and `process_folder` for all videos in a folder and its subfolders. A failed video does not stop the others.

Your own thresholds and model files are optional:

```python
from envisionhgdetector import GestureDetector
from envisionhgdetector.config_schema import Thresholds


detector = GestureDetector(
    model_type="cnn_b",
    config_path=None,   # None: use the model in the package
    weights_path=None,
    thresholds=Thresholds(gesture_threshold=0.5, min_gap_s=0.3, min_length_s=0.5),
)
```

These are the default thresholds. Gestures with a gap of at most `min_gap_s` seconds are joined, and gestures shorter than `min_length_s` seconds are removed.

### Labeled videos

Videos with the labels and a confidence graph are made from saved results, so run the detector first:

```python
from envisionhgdetector import label_video


label_video(video_path="input/example.mp4", output_folder="output/lightgbm")
```

All file-based inference, rendering, and postprocessing calls receive the dataset output root, not `videos/` or a per-video directory. `label_video_batch` does the same for all videos in a folder and its subfolders. For results of the combined detector, the video shows the combined label, and the graph has one line per model, so you can see where they disagree.

The older `video_output_folder` / `videos_output_folder` keyword names are replaced by `output_folder`. Realtime session output remains separate from this layout.

### Realtime API

```python
from envisionhgdetector import RealtimeGestureDetector


detector = RealtimeGestureDetector(
    confidence_threshold=0.2,
    min_gap_s=0.2,
    min_length_s=0.3,
)

raw_results, segments = detector.process_webcam(
    duration=30,
    camera_index=0,
    show_display=True,
    save_video=True,
    create_gesture_segments=True,
)
```

## Advanced Processing

After `GestureDetector.process_video()` or `process_folder()` has saved its results, you can cut detected gestures into clips, retrack their world landmarks, and calculate kinematic features and DTW distances. The complete process for a folder of videos:

```python
from envisionhgdetector import GestureDetector, PostProcessing

input_folder = "path/to/videos"
output_folder = "path/to/output"

detector = GestureDetector(model_type="cnn_b")
detector.process_folder(input_folder, output_folder)

post = PostProcessing(output_folder)
post.cut_by_segments_batch(videos_folder=input_folder)
post.extract_pose_from_videos_batch()
distances, names, features = post.compute_gesture_kinematics_dtw()
```

`distances` is the DTW matrix, `names` the gesture of each row and column, and `features` the kinematic features per gesture. Use `cut_by_segments` and `extract_pose_from_video` for a single video or clip.

## Output Files

> **Use a new output folder for every run.** The file names do not contain the model or the thresholds. Running the detector again with the same output folder overwrites the earlier results without a warning. Gesture clips of the earlier run stay in `postprocessing/segments/`, so `compare` and the advanced processing steps can also use gestures that are no longer in the results.

`GestureDetector.process_video()` writes its files to `videos/<video name>/inference/` in the `output_folder`. With a video named `example.mp4`, it produces:

| File | Contents |
| --- | --- |
| `example_predictions.csv` | Frame predictions, timestamps, and confidence values |
| `example_segments.csv` | Detected gesture intervals |
| `example_features.npy` | Extracted features. One row per video frame, `NaN` for frames without features, ex: because no person was found |
| `example_elan.eaf` | ELAN annotation |

With `elan_only=True`, the detector writes the `.eaf` file without the prediction, segment and feature files. The combined detector uses the same main filenames. It writes the features per model (`example_cnn_features.npy`, `example_lightgbm_features.npy`), and also the segments of each model (`example_cnn_b_segments.csv`, `example_lightgbm_segments.csv`).

`label_video` adds `example_labeled.mp4` in `postprocessing/`. The advanced processing steps create a folder per gesture in `postprocessing/segments/`, and `analysis/` with `dtw_distances.npy`, `kinematic_features.csv`, and `gesture_visualization.csv`. See the [folder layout](#saved-video-results-and-postprocessing).

`RealtimeGestureDetector.process_webcam()` writes a timestamped `output_realtime/session_YYYYMMDD_HHMMSS/` directory. It contains `raw_frame_results.csv` and `session_summary.csv`; when segments are found, it also contains `gesture_segments.csv` and `session_summary_detailed.csv`. Saving video produces `webcam_session.mp4`, and an ELAN file (`gesture_segments.eaf`) is created when saved video and segments are available.

## Shared Output Conventions

Prediction tables have one row per video frame, with these columns:

| Column | Meaning |
| --- | --- |
| `frame_index` | Position of the frame in the video |
| `timestamp` | The same in seconds |
| `prediction` | Final label, after joining gaps and removing short gestures |
| `raw_prediction` | Label of the model, before that step |
| `confidence` | Probability of the label in `prediction` |
| `gesture_confidence` | Probability of a gesture |
| `no_gesture_confidence` | Probability of no gesture |
| `prediction_available` | `False` if there is no result for this frame, ex: because no person was found |

Labels are defined in `state.py` as:

- `Gesture`
- `NoGesture`

Frames without a result count as `NoGesture`, with empty confidence values. Movements that are not gestures also count as `NoGesture`. The separate `Move` label and `MoveMode` of older versions no longer exist.

## Troubleshooting

### Missing TensorFlow or MediaPipe

Activate the environment used by the project, then rerun the import test. The package imports CNN and realtime components during initialization, so missing model dependencies can prevent even unrelated commands from importing.

### Missing model files

When no custom paths are provided, the detector uses the model files in `pre_built_models/` in the package. Use `--config` and `--weights` with `detect`, or `config_path` and `weights_path` in Python, when testing with local model artifacts. Always use the config that belongs to the weights.

### Warning about the LightGBM model

The shipped LightGBM model is in an older file format, so loading it gives a warning. You can still use it, but its predictions may be less accurate.

### A video fails

`process_folder` continues with the other videos, and lists the failed ones at the end and in the log file. A video fails if it cannot be read, or if it is too short: the CNN needs 25 frames (about 1 second), LightGBM needs 5. A video without a person does not fail, but has no gestures.

### No webcam

Use `webcam --camera-index 1` or another available device index. For automated or headless testing, use `webcam --test` instead of starting webcam processing.

<!-- ## Current Limitations

- Full runtime testing requires the project's machine-learning and video dependencies. -->
