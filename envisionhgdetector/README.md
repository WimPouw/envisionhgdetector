# EnvisionHGDetector usage guide

See [Installation](../README.md#installation) for package installation. See [development guide](../DEVELOPMENT.md) to update the code.

There are three usecases:

| Option | Command line | Python | Section |
| --- | --- | --- | --- |
| Find gestures in videos | `envisionhgdetector detect` | `GestureDetector`, `CombinedGestureDetector` | [Find gestures in videos](#find-gestures-in-videos) |
| Find gestures live | `envisionhgdetector webcam` | `RealtimeGestureDetector` | [Find gestures live](#find-gestures-live) |
| Post-processing: cut, retrack and compare the gestures | `envisionhgdetector postprocessing` | `PostProcessing` | [Post-processing](#post-processing) |

Add `--help` to see the options of a command, for example `envisionhgdetector detect --help`.

## Find gestures in videos

### Command line

```bash
envisionhgdetector detect path/to/videos path/to/results
```

The input is one video, or a folder with `.mp4` videos.

<details>
<summary><b>All options of detect</b></summary>

| Option | Default | Meaning |
| --- | --- | --- |
| `path/to/results` | `output_detection` | Folder for the results. Earlier results in it are overwritten |
| `--model` | `cnn_b` | `cnn_b`, `lightgbm` or `combined`: the mean of both shipped models, with equal weights |
| `--label-video` | off | Also make videos with the labels and a confidence graph |
| `--elan-only` | off | Only save the ELAN file. Not together with `--label-video`, which needs the other files |
| `--config path/to/config.yaml` | the shipped model | Your own model config. Not for `combined` |
| `--weights path/to/weights` | the shipped model | Your own model file: `.h5` for `cnn_b`, `.json` or `.pkl` for `lightgbm`. Not for `combined` |
| `--gesture-threshold` | 0.2 | Gesture probability from which a frame counts as a gesture |
| `--min-gap` | 0.2 | Join gestures with a gap of at most this many seconds |
| `--min-length` | 0.3 | Remove gestures shorter than this many seconds |

For example:

```bash
envisionhgdetector detect path/to/video.mp4 path/to/results --model lightgbm
envisionhgdetector detect path/to/videos path/to/results --model combined --label-video
```

Your own models or other weights in `combined` need the [Python class](#both-models-combined).

</details>

### Python

<details open>
<summary><b>One model</b></summary>

All arguments, with their defaults:

```python
from envisionhgdetector import GestureDetector, label_video_batch
from envisionhgdetector.config_schema import Thresholds

detector = GestureDetector(
    model_type="cnn_b",   # "cnn_b" or "lightgbm"; required
    config_path=None,     # None: the shipped model. Always use the config that belongs to the weights
    weights_path=None,
    thresholds=Thresholds(
        gesture_threshold=0.5,  # gesture probability from which a frame counts as a gesture
        min_gap_s=0.3,          # join gestures with a gap of at most this many seconds
        min_length_s=0.5,       # remove gestures shorter than this many seconds
    ),
)

# All videos in a folder and its subfolders. A failed video does not stop the others
results = detector.process_folder(
    "path/to/videos",
    "path/to/results",
    video_pattern="*.mp4",
    elan_only=False,      # True: only save the ELAN file
)

# One video
detector.process_video("path/to/video.mp4", "path/to/results", elan_only=False)

# One video, without saving anything
predictions, stats, segments, features, timestamps = detector.predict_video("path/to/video.mp4", stride=1)

# Videos with the labels and a confidence graph, made from the saved results
label_video_batch(
    "path/to/videos",
    "path/to/results",
    plot_confidence=True,     # draw the confidence graph; needs the saved predictions
    target_fps=None,
    gesture_threshold=None,   # line in the graph; None: 0.5, the default of Thresholds
    window_duration=None,     # seconds shown in the graph; None: 10
    video_extension=".mp4",
)
```

The Python API uses higher thresholds than the command line. `features` has one row per video frame, like `predictions`, with `NaN` for frames without features. `process_folder` returns one result per video, with `error` set for the videos that failed. `label_video("path/to/video.mp4", "path/to/results")` labels one video.

All file-based inference, rendering, and postprocessing calls receive the dataset output root, not `videos/` or a per-video directory. `label_video_batch` does the same for all videos in a folder and its subfolders. For results of the combined detector, the video shows the combined label, and the graph has one line per model, so you can see where they disagree.

</details>

### Both models combined

<details>
<summary><b>CombinedGestureDetector</b></summary>

On the command line, `--model combined` uses both shipped models with equal weights. In Python, each model can get its own weight, config and model file:

```python
from envisionhgdetector import CombinedGestureDetector
from envisionhgdetector.config_schema import Thresholds

detector = CombinedGestureDetector(
    cnn_weight=0.5,             # how much each model counts; only their ratio matters
    lgbm_weight=0.5,
    cnn_config_path=None,       # None: the shipped models
    cnn_weights_path=None,
    lightgbm_config_path=None,
    lightgbm_weights_path=None,
    thresholds=Thresholds(gesture_threshold=0.5),  # the same for both models and the combined result
)

result = detector.process_video(video_path="path/to/video.mp4", output_folder="path/to/results", stride=1)
```

Use `process_folder` for all videos in a folder and its subfolders.

The combined detector:

- Runs CNN and LightGBM predictions.
- Aligns model results by `frame_index`.
- Calculates the weighted mean of the two gesture probabilities. From `gesture_threshold`, a frame counts as a gesture. If only one model has a result for a frame, that result is used.
- Joins short gaps, removes short gestures, and creates the combined segments.
- Saves prediction and segment CSV files. `gesture_confidence` is the mean. The results of each model are saved too, ex: `cnn_b_gesture_confidence`, `cnn_b_prediction` and `cnn_b_raw_prediction`.
- Saves the features of each model.
- Creates an ELAN annotation.

</details>

### From landmarks

<details>
<summary><b>Use world landmarks you already have</b></summary>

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

</details>

## Find gestures live

The webcam uses the shipped LightGBM model, on every camera frame.

### Command line

First check that the detector loads, without opening the webcam:

```bash
envisionhgdetector webcam --test
```

Then start it with the default camera. Press `Q` in the preview window to stop:

```bash
envisionhgdetector webcam
```

<details>
<summary><b>All options of webcam</b></summary>

| Option | Default | Meaning |
| --- | --- | --- |
| `--duration 30` | until you press `Q` | Stop after this many seconds |
| `--camera-index 1` | 0 | Which camera to use |
| `--output-folder path/to/folder` | `output_realtime` | Folder for the sessions |
| `--no-display` | off | Do not show the preview window |
| `--no-save-video` | off | Do not save the video |
| `--no-create-gesture-segments` | off | Only save the result of every frame |
| `--gesture-threshold` | 0.2 | Gesture probability from which a frame counts as a gesture |
| `--min-gap` | 0.2 | Join gestures with a gap of at most this many seconds |
| `--min-length` | 0.3 | Remove gestures shorter than this many seconds |

Every session gets its own folder `session_YYYYMMDD_HHMMSS/`. The files are listed under [Output Files](#output-files).

Show the results of the newest session, or of a specific one:

```bash
envisionhgdetector webcam --analyze
envisionhgdetector webcam --analyze output_realtime/session_20260923_120000
```

</details>

### Python

<details>
<summary><b>RealtimeGestureDetector</b></summary>

All three thresholds are required:

```python
from envisionhgdetector import RealtimeGestureDetector

detector = RealtimeGestureDetector(
    confidence_threshold=0.2,  # used during the detection
    min_gap_s=0.2,             # used afterwards, to make the gesture segments
    min_length_s=0.3,
)

raw_results, segments = detector.process_webcam(
    duration=None,                 # seconds; None: until you press Q
    camera_index=0,
    show_display=True,
    save_video=True,
    create_gesture_segments=True,
    output_folder=None,            # None: output_realtime
    output_fps=20.0,               # frame rate of the saved video
    verbose=False,
)

# Show the results of an earlier session
detector.load_and_analyze_session("output_realtime/session_20240621_143022/")
```

</details>

## Post-processing

Post-processing of the results of `detect`: cut every gesture out of the videos, track the body in each clip, and calculate the kinematic features and the DTW distances between all gestures. Explore the result in the [dashboard](#dashboard).

### Command line

Run `detect` first, and use the same two folders:

```bash
envisionhgdetector postprocessing path/to/videos path/to/results
```

### Python

<details>
<summary><b>PostProcessing</b></summary>

```python
from envisionhgdetector import PostProcessing

post = PostProcessing("path/to/results")   # the results folder of the detector

post.cut_by_segments_batch(videos_folder="path/to/videos", video_pattern=".mp4", video_scope="full")
post.extract_pose_from_videos_batch(video_pattern=".mp4", blank_frame=False, video_scope="segments")  # blank_frame=True: draw on a blank frame
distances, names, features = post.compute_gesture_kinematics_dtw(max_gap=3)  # max_gap: most missing frames in a row per coordinate
```

`distances` is the DTW matrix, `names` the gesture of each row and column, and `features` the kinematic features per gesture. Use `cut_by_segments` and `extract_pose_from_video` for a single video or clip.

Without `videos_folder`, cutting uses labeled full videos already saved in the
results root's `videos/` folder, so create them first with `label_video_batch`. Segment discovery selects source clips and excludes their retracked
videos. DTW checks that every clip has world landmarks and a valid video frame
rate before computing features or distances; each clip's frame rate is used for
its kinematics.

DTW saves the binary matrix `dtw_distances.npy` and the table `kinematic_features.csv` under `path/to/results/analysis/`.
`return_path` determines this location from the output root and `DIRS.ANALYSIS`.

Both analysis CSVs use a single identifier column, `video_id`:
`kinematic_features.csv` contains `video_id` plus feature columns, and
`gesture_visualization.csv` contains `video_id,x,y`.

</details>

### Dashboard

<details>
<summary><b>Open the dashboard</b></summary>

The dashboard shows the results of the advanced processing in your browser: the gesture similarity space, the video and the kinematic features of a gesture you click, and the distributions of the features. Nothing is uploaded. Download the repository, then open it in one of two ways:

- **Directly:** double-click `envisionhgdetector/dashboard/dashboard.html`. On Windows, this opens it in your default browser.
- **With a local server:** Chrome and Edge can then remember your folder for the next time. Run this in the repository folder, and open http://localhost:8000/dashboard.html:
  ```bash
  python -m http.server 8000 --bind 127.0.0.1 --directory envisionhgdetector/dashboard
  ```

Then choose your output folder.

</details>

## Output Files

> **Use a new output folder for every run.** The file names do not contain the model or the thresholds. Running the detector again with the same output folder overwrites the earlier results without a warning. Gesture clips of the earlier run stay in `postprocessing/segments/`, so post-processing can also use gestures that are no longer in the results.

<details>
<summary><b>Folder layout</b></summary>

```text
path/to/results/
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
writes a log file in the results folder, which lists the videos that failed. Outputs of
older versions are not moved automatically into this layout.

The results are saved under the file name of the video, so give every video a
different name, also in subfolders.

</details>


<details>
<summary><b>Files of every step</b></summary>

`GestureDetector.process_video()` writes its files to `videos/<video name>/inference/` in the `output_folder`. With a video named `example.mp4`, it produces:

| File | Contents |
| --- | --- |
| `example_predictions.csv` | Frame predictions, timestamps, and confidence values |
| `example_segments.csv` | Detected gesture intervals |
| `example_features.npy` | Extracted features. One row per video frame, `NaN` for frames without features, ex: because no person was found |
| `example_elan.eaf` | ELAN annotation with the time-aligned segments, to check the results or to continue in ELAN |

Every run of `process_folder` also writes a log file in the output folder, which lists the videos that worked and those that failed.

With `elan_only=True`, the detector writes the `.eaf` file without the prediction, segment and feature files. The combined detector uses the same main filenames. It writes the features per model (`example_cnn_features.npy`, `example_lightgbm_features.npy`), and also the segments of each model (`example_cnn_b_segments.csv`, `example_lightgbm_segments.csv`).

`label_video` adds `example_labeled.mp4` in `postprocessing/`: the video with the labels and a confidence graph, to check the detection quickly. See the folder layout above.

The advanced processing steps create:

| File | Contents |
| --- | --- |
| `postprocessing/segments/<segment name>/` | One folder per gesture, with its clip, named `video_name_segment_N_Gesture_start_end.mp4`, and its features |
| `*_tracked.mp4` | The clip with the detected body landmarks drawn on it, in the same folder |
| `*_world_landmarks.npy`, `*_image_landmarks.npy` | 3D world coordinates and image coordinates of the landmarks |
| `*_world_visibility_scores.npy`, `*_image_visibility_scores.npy` | Visibility scores of the landmarks |
| `analysis/dtw_distances.npy` | Dynamic Time Warping distance matrix between all gestures |
| `analysis/kinematic_features.csv` | Kinematic features per gesture, see [Shared Output Conventions](#shared-output-conventions) |
| `analysis/gesture_visualization.csv` | UMAP projection of the DTW distances, for the dashboard |

`RealtimeGestureDetector.process_webcam()` writes a timestamped `output_realtime/session_YYYYMMDD_HHMMSS/` directory:

| File | Contents |
| --- | --- |
| `raw_frame_results.csv` | Results per frame during the recording: predictions, confidence scores and timestamps |
| `session_summary.csv` | Settings and statistics of the session |
| `gesture_segments.csv` | Segments after the gap and length filters, when gestures were found |
| `session_summary_detailed.csv` | The summary with one row per gesture, when gestures were found |
| `webcam_session.mp4` | Video of the session with the live detection drawn on it, when the video is saved |
| `gesture_segments.eaf` | ELAN annotation, when the video is saved and gestures were found |

</details>

## Shared Output Conventions

<details>
<summary><b>Columns of the prediction and segment tables, and the kinematic features</b></summary>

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

Frames without a result count as `NoGesture`, with empty confidence values. Movements that are not gestures also count as `NoGesture`.

Segment tables have one row per gesture:

| Column | Meaning |
| --- | --- |
| `start_time`, `end_time` | Start and end in seconds |
| `start_frame_idx`, `end_frame_idx` | Start and end in frames |
| `duration` | Length in seconds |
| `prediction` | Label of the segment |
| `segment_idx` | Number of the segment in the video |

`kinematic_features.csv` has, per gesture:

- Spatial features: use of the gesture space (McNeillian space), volume, height
- Temporal features: duration, holds, number of submovements. `duration`, `hold_time` and `hold_avg_duration` are in seconds
- Dynamic features: peak speeds, accelerations, jerk

</details>

## Troubleshooting

<details>
<summary><b>The command is not found</b></summary>

Use `python -m envisionhgdetector.use_cli` in place of `envisionhgdetector`, for example `python -m envisionhgdetector.use_cli detect --help`.

</details>

<details>
<summary><b>Missing TensorFlow or MediaPipe</b></summary>

Activate the environment used by the project, then check the import:

```bash
python -c "import envisionhgdetector; print('import ok')"
```

If it still fails, install the missing package. The package imports CNN and realtime components during initialization, so missing model dependencies can prevent even unrelated commands from importing.

</details>

<details>
<summary><b>Missing model files</b></summary>

When no custom paths are provided, the detector uses the model files in `pre_built_models/` in the package. Use `--config` and `--weights` with `detect`, or `config_path` and `weights_path` in Python, when testing with local model artifacts. Always use the config that belongs to the weights.

</details>

<details>
<summary><b>Warning about the LightGBM model</b></summary>

The shipped LightGBM model is in an older file format, so loading it gives a warning. You can still use it, but its predictions may be less accurate.

</details>

<details>
<summary><b>A video fails</b></summary>

`process_folder` continues with the other videos, and lists the failed ones at the end and in the log file. A video fails if it cannot be read, or if it is too short: the CNN needs 25 frames (about 1 second), LightGBM needs 5. A video without a person does not fail, but has no gestures.

</details>

<details>
<summary><b>No webcam</b></summary>

Use `webcam --camera-index 1` or another available device index. For automated or headless testing, use `webcam --test` instead of starting webcam processing.

</details>

<!-- ## Current Limitations

- Full runtime testing requires the project's machine-learning and video dependencies. -->
