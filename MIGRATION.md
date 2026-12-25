# Moving from version 3 to version 4

Version 4.0.0 changes the Python API, the output files and the models. Code and scripts written for 3.0.1 need
changes. This page lists what changed and what to do. The details of the new API are in the
[usage guide](envisionhgdetector/README.md).

Versions 3.0.3 to 3.0.8 were built while this work was going on, so they already have some of these changes. This page
compares with 3.0.1.

## In short

- **The models are new.** The 3-class CNN (Gesture, Move, NoGesture) is gone. Use `cnn_b` or `lightgbm`. There is no
  Move label any more: movements that are not gestures count as NoGesture.
- **Results change.** New models, new default thresholds and a new way of turning windows into frame labels give
  different labels than 3.0.1 for the same video.
- **Combined mode is a separate class**, `CombinedGestureDetector`.
- **Thresholds are passed as one `Thresholds` object**, by name.
- **Output files have new places, names and columns.** Old outputs are not converted: run the detector again.
- **Labelled videos are a separate step.** `process_folder` no longer makes them.
- **Errors are raised** instead of being printed and returned as empty results.
- **New:** a command line (`envisionhgdetector detect`, `webcam`, `postprocessing`), and a training folder to train your own
  models.

## 1. Install

Install version 4 in a new environment, as in [Installation](README.md#installation) in the main README (also for Macs
with an Apple chip). Version 4 needs different library versions, and the old ones can no longer be installed (MediaPipe
0.10.7 is not on PyPI any more):

| Library | 3.0.1 | 4.0.0 |
|---|---|---|
| MediaPipe | 0.10.7 | 0.10.21 |
| protobuf | below 4 | 4.x |
| numpy | 1.21 or later | 1.26 or later, below 2 |
| TensorFlow (CPU) | 2.15.1 | 2.15.1 |
| LightGBM | 3.3.0 or later | 4.7.0 |
| scikit-learn | 1.0.0 or later | 1.7.2 |


## 2. Create a detector

The model must be named; there is no default any more.

| 3.0.1 | 4.0.0 |
|---|---|
| `GestureDetector()` or `GestureDetector(model_type="cnn")` | `GestureDetector(model_type="cnn_b")` |
| `GestureDetector(model_type="lightgbm")` | `GestureDetector(model_type="lightgbm")` |
| `GestureDetector(model_type="combined")` | `CombinedGestureDetector()` |
| `GestureDetector(config=Config(...))` | `GestureDetector(model_type=..., config_path=..., weights_path=...)` with a YAML config file |

Before:

```python
from envisionhgdetector import GestureDetector

detector = GestureDetector(model_type="cnn", motion_threshold=0.7, gesture_threshold=0.7,
                           min_gap_s=0.5, min_length_s=0.5)
```

After:

```python
from envisionhgdetector import GestureDetector
from envisionhgdetector.config_schema import Thresholds

detector = GestureDetector(
    model_type="cnn_b",
    thresholds=Thresholds(gesture_threshold=0.7, min_gap_s=0.5, min_length_s=0.5),
)
```

Combined mode:

```python
from envisionhgdetector import CombinedGestureDetector
from envisionhgdetector.config_schema import Thresholds

detector = CombinedGestureDetector(cnn_weight=0.5, lgbm_weight=0.5, thresholds=Thresholds(gesture_threshold=0.5))
```

See [Combined Detector](envisionhgdetector/README.md#both-models-combined).

## 3. Thresholds

| 3.0.1 | 4.0.0 |
|---|---|
| `motion_threshold` and `gesture_threshold` (CNN) | one `gesture_threshold`. The 3-class CNN had a probability of motion and one of Gesture against Move; CNN-B has one probability of a gesture, so there is no direct translation. Start from your old `gesture_threshold`, and check the results |
| `gesture_threshold`, `min_gap_s`, `min_length_s` as arguments of `GestureDetector` | `thresholds=Thresholds(gesture_threshold=..., min_gap_s=..., min_length_s=...)`, by name |
| `cnn_motion_threshold`, `cnn_gesture_threshold`, `lgbm_threshold` (combined) | one `Thresholds` for both models and the combined result |
| `gesture_class_bias` | removed (it moved probability between Gesture and Move) |
| `detector.set_thresholds(...)` | create the detector with the thresholds |


## 4. Process videos

`process_folder(input_folder, output_folder)` keeps its name. What changed:

- It also finds videos in subfolders. Give every video a different file name: results are saved under the file name, so
  two videos with the same name overwrite each other.
- It no longer makes labelled videos. Make them afterwards from the saved results:

  ```python
  from envisionhgdetector import label_video_batch

  label_video_batch(videos_input_folder="path/to/videos", output_folder="path/to/output")
  ```

  or on the command line: `envisionhgdetector detect videos output --label-video`.
- It continues when a video fails, lists the failures at the end, and writes a log file in the output folder. The
  result of a failed video has an `error` entry.
- `elan_only=True` writes only the ELAN file.
- New: `process_video(video_path, output_folder)` for one video. It raises an error if the video cannot be processed.

`predict_video` still returns predictions, statistics, segments, features and timestamps. It now raises an error
instead of returning empty tables.

## 5. Output files

Use a new, empty output folder: results of 3.0.1 are not moved or converted, and a second run into the same folder
overwrites the first without a warning.

**Places and names**, for a video `example.mp4`:

| 3.0.1 | 4.0.0 |
|---|---|
| `<out>/example.mp4_predictions.csv` | `<out>/videos/example/inference/example_predictions.csv` |
| `<out>/example.mp4_segments.csv` | `<out>/videos/example/inference/example_segments.csv` |
| `<out>/example.mp4_features.npy` | `<out>/videos/example/inference/example_features.npy` |
| `<out>/example.mp4.eaf` | `<out>/videos/example/inference/example_elan.eaf` |
| `<out>/labeled_example.mp4` | `<out>/videos/example/postprocessing/example_labeled.mp4` |
| — | `<out>/<date>_<time>.log` |

See [the folder layout](envisionhgdetector/README.md#output-files).

**Prediction table** (`_predictions.csv`), with the columns of the 3.0.1 CNN:

| 3.0.1 | 4.0.0 |
|---|---|
| `time` | `timestamp` |
| — | `frame_index` |
| `Gesture_confidence` | `gesture_confidence` |
| `NoGesture_confidence` | `no_gesture_confidence` |
| `Move_confidence`, `has_motion` | removed |
| the label | `prediction` (after joining gaps and removing short gestures) and `raw_prediction` (before) |
| — | `confidence`: the probability of the label in `prediction` |
| — | `prediction_available`: `False` where there is no result, e.g. no person found |
| CNN: one row per frame the model used | one row per video frame, for every model |

Frames without a person are NoGesture, with empty confidence values. All columns are explained in
[Shared Output Conventions](envisionhgdetector/README.md#shared-output-conventions).

**Segment table** (`_segments.csv`): `label` and `labelid` become `prediction` and `segment_idx`; `start_frame_idx` and
`end_frame_idx` are new. `start_time`, `end_time` and `duration` stay.

**Features** (`_features.npy`): one row per video frame, `NaN` where there are no features (3.0.1: only the frames the
model used).

**Combined mode:** the table has the combined columns plus each model's (`cnn_b_gesture_confidence`,
`cnn_b_prediction`, ...). The ELAN file has one tier with the combined label (3.0.1: one tier per model); the segments
of each model are in `example_cnn_b_segments.csv` and `example_lightgbm_segments.csv`.

## 6. Gesture analysis and the dashboard

The analysis methods moved from `GestureDetector` to `PostProcessing`, which works on the output folder of the
detector:

| 3.0.1 | 4.0.0 |
|---|---|
| `detector.retrack_gestures(input_folder, output_folder)` | `PostProcessing(output_folder).extract_pose_from_videos_batch()` |
| `detector.analyze_dtw_kinematics(landmarks_folder, output_folder)` | `PostProcessing(output_folder).compute_gesture_kinematics_dtw()` |
| `cut_video_by_segments` | `PostProcessing(output_folder).cut_by_segments_batch(videos_folder=...)` |
| `dtw_distances.csv` | `analysis/dtw_distances.npy` |
| `gesture_id` / `gesture` columns | `video_id` |
| `hold_avg_duration` in frames | in seconds |
| `detector.prepare_gesture_dashboard(...)` and the Dash app | open `dashboard/dashboard.html` in a browser, see the [usage guide](envisionhgdetector/README.md#dashboard) |

```python
from envisionhgdetector import GestureDetector, PostProcessing

detector = GestureDetector(model_type="cnn_b")
detector.process_folder("path/to/videos", "path/to/output")

post = PostProcessing("path/to/output")
post.cut_by_segments_batch(videos_folder="path/to/videos")
post.extract_pose_from_videos_batch()
distances, names, features = post.compute_gesture_kinematics_dtw()
```

Run the analysis again on new detector results: files of 3.0.1 cannot be read.

## 7. Webcam

`RealtimeGestureDetector` stays. What changed:

- `process_webcam(apply_post_processing=...)` is now `process_webcam(create_gesture_segments=...)`.
- `set_refinement_parameters` is removed: pass `min_gap_s` and `min_length_s` when creating the detector.
- The functions of `demo_webcam_realtime.py` are commands now: `envisionhgdetector webcam` (instead of
  `run_webcam_demo`), `webcam --test` (`quick_test`) and `webcam --analyze` (`analyze_previous_session`).

## 8. Removed classes and functions

| 3.0.1 | 4.0.0 |
|---|---|
| `Config`, `config.py` | YAML config files next to the models, see `envisionhgdetector/pre_built_models/` |
| `GestureModel` (3-class CNN), `make_model` | `CNNGestureModel` (CNN-B) |
| `CombinedGestureModel`, `CombinedConfig`, `load_combined_model` | `CombinedGestureDetector` |
| `label_video_combined` | `label_video`: in combined mode it draws one line per model |
| `LightGBMGestureModel.predict_frame`, `set_confidence_threshold` | removed; use the detectors |

## 9. Your own models

The shipped models of 3.0.1 are replaced. Models you trained for 3.0.1 cannot be loaded: every model now needs a config
file that states its features, window length and frame rate, and the 3-class CNN no longer exists. To train models
for version 4, see the [training guide](training/README.md). A LightGBM model in the older `.pkl` format still loads,
with a warning; new LightGBM models are saved as `.json`.

## 10. New in version 4

- A command line: `envisionhgdetector detect` (videos or folders, any model, labelled videos, ELAN only),
  `envisionhgdetector webcam` and `envisionhgdetector postprocessing`. See
  the [usage guide](envisionhgdetector/README.md).
- Combined mode works on videos of any frame rate.
- Feature sets are chosen in the config, including sets without the visibility scores.
- Training for both models in `training/`, and the corpus creation pipeline in `data_preparation/`.
