# Development guide

For people who change the code. Install from source first, see [Installation](README.md#installation) in the main README. To use the package, see the [usage guide](envisionhgdetector/README.md). To make the training clips from the corpora, see the [data preparation guide](data_preparation/README.md). To train models, see the [training guide](training/README.md).

## Tests

```bash
pip install -r requirements-dev.txt -r training/requirements.txt
pytest
```

`requirements-dev.txt` has the tools for changing the code (`pytest`, `black`); `training/requirements.txt` has what training adds. Neither installs TensorFlow again, so they work with the GPU setup too.

The tests in `tests/automatic` run on the CPU and need no data of your own. `tests/manual` has scripts that need your own videos or a webcam.

## Where things are

| Folder or file | Content |
|---|---|
| `envisionhgdetector/detectors/` | `GestureDetector` for videos, `RealtimeGestureDetector` for webcams |
| `envisionhgdetector/models/` | The CNN and LightGBM |
| `envisionhgdetector/features/` | Everything that turns landmarks into model input. Training uses it too |
| `envisionhgdetector/config_schema.py` | The settings a config file must have |
| `envisionhgdetector/default_config.py` | Which config and weights belong to which model |
| `envisionhgdetector/pre_built_models/` | The shipped models with their configs |
| `envisionhgdetector/analysis/`, `rendering/`, `dashboard/` | Kinematic analysis, labelled videos, dashboard |
| `data_preparation/` | The corpus creation pipeline: cuts Gesture and NoGesture clips from the corpora, with the clips info files, and the train/test split. Its own requirements. Not part of the published package |
| `training/` | Training scripts. Not part of the published package |

### From corpora to a model

<details>
<summary>The four steps</summary>

1. `data_preparation/` cuts the clips from the corpora and writes a clips info file per video, with the annotated and the padded time of every clip.
2. `training/build_dataset.py` runs MediaPipe on the clips and makes one dataset `.npz`; with `--clips-info` it adds the annotated time.
3. `training/train.py` trains and evaluates a model on it. Its holdout split (`greedy_split_speakers` in `training/envision_training/data.py`) is copied from `data_preparation/train_test_split/split_pipeline.py`.
4. A trained model goes to `envisionhgdetector/pre_built_models/` with its config.

</details>

### From video to gestures

<details>
<summary>The six steps</summary>

1. `get_frame_step` decides which frames the model uses, based on `target_fps` in the config.
2. `extract_video_features` runs MediaPipe on these frames and computes the values per frame.
3. The model cuts them into windows and predicts a label and a gesture probability.
4. `create_predictions` makes a table with one row per video frame. It is the same for all models.
5. `postprocess_predictions` joins gestures with a short gap and removes short ones.
6. `create_segments` makes one segment of every run of Gesture frames.

Frames without a person are NoGesture, with `prediction_available` = False.

</details>

### The dashboard

<details>
<summary>Its files, and what to know when changing it</summary>

`envisionhgdetector/dashboard/` is a web page that runs only in the browser: `dashboard.html` and its scripts, no Python. How to open it is in the [usage guide](envisionhgdetector/README.md#dashboard).

| File | Content |
|---|---|
| `theme.js` | Applies the saved theme before the page is drawn, and saves theme changes |
| `main.js` | Entry point: the selected gesture, shared by all charts, and the feature controls |
| `npy.js` | Reads float32 and float64 `.npy` files with typed arrays (no pickle or eval) |
| `data.js` | Reads the CSV files and the DTW matrix, and checks the analysis files |
| `folders.js` | Choosing the folder, saving its handle, and opening it again next time |
| `plots.js` | The Plotly charts of the similarity and the kinematics, with hover, click and keyboard events |
| `video.js` | Plays the video of a gesture, the tracked or the original one |
| `vendor/plotly-3.7.0.min.js` | Plotly.js 3.7.0 (MIT license), copied from `package_data/plotly.min.js` of the Plotly Python package ([release](https://github.com/plotly/plotly.js/releases/tag/v3.7.0)) |

- **Plotly:** the package does not install Plotly; the dashboard always uses the file in `vendor/`, so new Plotly versions change nothing. To update it, replace the file with the new `plotly.min.js`, change its name in `dashboard.html`, and check the charts.
- **What the browser saves:** only the handle of the chosen folder, in IndexedDB, never the data itself. The theme is saved in localStorage. To stop the folder from opening again by itself, set `AUTO_RESTORE_FOLDER` in `main.js`.
- **Missing DTW distances** (`NaN` in the matrix) do not stop the data from loading: those pairs get no similarity line and no distance in the tooltip, in both directions if either side is missing. Negative or infinite distances, an asymmetric matrix, a wrong diagonal, or a matrix that does not match the number of gestures still give an error.
- **Memory:** choosing a folder reads the list of its folders and files, and the whole DTW matrix is loaded, so many gestures need much memory.

</details>

## Rules

- **Training and inference share code.** Anything that affects the model input belongs in `envisionhgdetector/`, and training imports it. Never copy it.
- **Values are in the config files.** The schema has no defaults, so a missing or misspelled name gives an error.
- **Errors are raised, not printed.** Only functions for a whole folder continue after a failed video, and they list the failures at the end.

## Add a setting

<details>
<summary>Steps</summary>

1. Add the field to its class in `config_schema.py`, without a default.
2. Use it in the code.
3. Add it to the configs in `training/configs/` and `envisionhgdetector/pre_built_models/`.
4. To search for a good value, add it to the `sweep` section of the training config, under the section it belongs to.

</details>

## Add a feature set

<details>
<summary>Steps, and the feature sets that cannot be used</summary>

1. Write the function in `features/`. There are two kinds:
   - **Per frame:** gets the MediaPipe results of one frame, and returns its values. The CNN needs this kind.
   - **Per window:** gets the 92 `world` values of every frame, and returns one row per window. LightGBM needs this kind.
2. Add it to `FEATURE_SETS` in [registry.py](envisionhgdetector/features/registry.py), with the names of its values.
3. Set its name as `features.set` in the config, and train the model again.

When the values of an existing feature set change, raise its `version`. LightGBM models store the version, and then refuse to load with the wrong features.

The training data only has world landmarks. A per-frame set can only be used for training if it can be made from them, with the function `from_world` in the registry. Other per-frame sets need a new dataset and changes in `build_dataset.py`, `data.py` and `cnn_trainer.py`.

`basic` and `extended` cannot be selected, because some of their values are wrong. The registry says why. They are per-frame sets for the CNN, made from the pose data of MediaPipe Holistic:

- `basic` (41 values): 29 engineered features (head rotations, hand positions and movements, distances between body landmarks, normalised measures), 6 visibility scores and 6 features that tell movements apart.
- `extended` (61 values): `basic` and 20 hand shape features.

The shipped models use `world` (CNN, 92 values) and the 100 engineered features of LightGBM.

The CNN setting `model.preprocessing` (not a feature set) can be `basic` or `enhanced`. Every model so far uses `basic`, as the old training code always did; `enhanced` has never been trained and has a known problem: the second differences of the second frame of each window equal its first differences, because the first frame is filled with zeros. Fix that before training with it.

</details>

## Add a model

<details>
<summary>Steps in the package and in training</summary>

In `envisionhgdetector/`:

1. Add its name to `ModelNames` and `VALID_MODEL_NAMES_LITERAL` in `state.py`.
2. Add its classes to `config_schema.py`: one for the config file, one for what the model needs at inference.
3. Write the model in `models/`, as a subclass of `ModelTemplate`. Make the predictions with `create_predictions`, so that everything after it works.
4. Add it to the three dictionaries in `default_config.py`, to `MODEL_CLASS_MAPPING` in `detectors/detector.py`, and to `__init__.py`.
5. Put its config and weights in `pre_built_models/`.

In `training/`:

1. Write a subclass of `Trainer` with `fit`, `predict`, `info` and `save`. Cross-validation, holdout and final training then work without changes.
2. Add its config class to `Config` in `trainer.py`.
3. In `train.py`, add it to `TRAINERS` and `WANDB_PROJECTS`, and set what `--quick` does in `load_config`.
4. Add `training/configs/<model>.yaml`.

Many tests run for every name in `VALID_MODEL_NAMES`, so they include the new model. Some have model-specific settings to extend.

`RealtimeGestureDetector` only uses LightGBM, and `CombinedGestureDetector` only the CNN and LightGBM.

</details>

## Add a class

<details>
<summary>What to change</summary>

The code assumes two classes, Gesture and NoGesture. For a third one, such as Move (movements that are not gestures), change at least:

- **Data:** give the clips their own label folder, and allow it in `build_dataset.py`.
- **Labels:** `Labels`, `LABELS_LITERAL` and `color_map` in `state.py`, and `class_labels` in the configs.
- **CNN:** it has one output, the gesture probability. It needs one output per class, and another loss in `cnn_trainer.py`.
- **Training:** the label check in `trainer.py`, `Trainer.predict`, and `evaluate_windows` in `evaluation.py`.
- **Predictions:** `create_predictions`, `postprocess_predictions` and `create_segments` in `utils.py`, and everything that reads their tables: label videos, ELAN files and the combined detector.

LightGBM already has one output per class, but the detector only uses the one for Gesture. All models must be trained again.

</details>
