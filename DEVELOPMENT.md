# Development guide

For people who change the code. To use the package, see the [usage guide](envisionhgdetector/README.md). To make the training clips from the corpora, see the [data preparation guide](data_preparation/README.md). To train models, see the [training guide](training/README.md).

## Setup

Run this in the repository folder:

```bash
conda create -n envisionhg-dev python=3.10
conda activate envisionhg-dev
pip install -e .
```

This installs TensorFlow for the CPU, which is enough for inference and the tests.

### GPU

Only needed to train the CNN faster, and only for NVIDIA GPUs.

**Linux:** use these commands in place of `pip install -e .`:

```bash
sed 's/tensorflow-cpu==2.15.1/tensorflow[and-cuda]==2.15.1/' requirements.txt > /tmp/requirements-gpu.txt
pip install -r /tmp/requirements-gpu.txt
pip install --no-deps -e .
```

`pip check` then reports that `tensorflow-cpu` is missing. That is expected.

**Windows:** TensorFlow 2.15 cannot use the GPU in Windows itself, only in WSL2 (Linux inside Windows).

1. In PowerShell as administrator, run `wsl --install`, and restart the computer.
2. Install the NVIDIA driver in Windows, not in WSL2.
3. Open Ubuntu from the Start menu, install Conda and get the repository there, and follow the Linux steps.

**Mac:** Macs have no NVIDIA GPU, so training runs on the CPU. Macs with an Apple chip (M1 or later) also need another TensorFlow package, because `tensorflow-cpu` 2.15.1 does not exist for them. Use these commands in place of `pip install -e .`:

```bash
sed 's/tensorflow-cpu==2.15.1/tensorflow==2.15.1/' requirements.txt > /tmp/requirements-mac.txt
pip install -r /tmp/requirements-mac.txt
pip install --no-deps -e .
```

To check if TensorFlow finds the GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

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

1. `data_preparation/` cuts the clips from the corpora and writes a clips info file per video, with the annotated and the padded time of every clip.
2. `training/build_dataset.py` runs MediaPipe on the clips and makes one dataset `.npz`; with `--clips-info` it adds the annotated time.
3. `training/train.py` trains and evaluates a model on it. Its holdout split (`greedy_split_speakers` in `training/envision_training/data.py`) is copied from `data_preparation/train_test_split/split_pipeline.py`.
4. A trained model goes to `envisionhgdetector/pre_built_models/` with its config.

### From video to gestures

1. `get_frame_step` decides which frames the model uses, based on `target_fps` in the config.
2. `extract_video_features` runs MediaPipe on these frames and computes the values per frame.
3. The model cuts them into windows and predicts a label and a gesture probability.
4. `create_predictions` makes a table with one row per video frame. It is the same for all models.
5. `postprocess_predictions` joins gestures with a short gap and removes short ones.
6. `create_segments` makes one segment of every run of Gesture frames.

Frames without a person are NoGesture, with `prediction_available` = False.

## Rules

- **Training and inference share code.** Anything that affects the model input belongs in `envisionhgdetector/`, and training imports it. Never copy it.
- **Values are in the config files.** The schema has no defaults, so a missing or misspelled name gives an error.
- **Errors are raised, not printed.** Only functions for a whole folder continue after a failed video, and they list the failures at the end.

## Add a setting

1. Add the field to its class in `config_schema.py`, without a default.
2. Use it in the code.
3. Add it to the configs in `training/configs/` and `envisionhgdetector/pre_built_models/`.
4. To search for a good value, add it to the `sweep` section of the training config, under the section it belongs to.

## Add a feature set

1. Write the function in `features/`. There are two kinds:
   - **Per frame:** gets the MediaPipe results of one frame, and returns its values. The CNN needs this kind.
   - **Per window:** gets the 92 `world` values of every frame, and returns one row per window. LightGBM needs this kind.
2. Add it to `FEATURE_SETS` in [registry.py](envisionhgdetector/features/registry.py), with the names of its values.
3. Set its name as `features.set` in the config, and train the model again.

When the values of an existing feature set change, raise its `version`. LightGBM models store the version, and then refuse to load with the wrong features.

The training data only has world landmarks. A per-frame set can only be used for training if it can be made from them, with the function `from_world` in the registry. Other per-frame sets need a new dataset and changes in `build_dataset.py`, `data.py` and `cnn_trainer.py`.

`basic` and `extended` cannot be selected, because some of their values are wrong. The registry says why.

The CNN setting `model.preprocessing` (not a feature set) can be `basic` or `enhanced`. Every model so far uses `basic`, as the old training code always did; `enhanced` has never been trained and has a known problem: the second differences of the second frame of each window equal its first differences, because the first frame is filled with zeros. Fix that before training with it.

## Add a model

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

## Add a class

The code assumes two classes, Gesture and NoGesture. For a third one, such as Move (movements that are not gestures), change at least:

- **Data:** give the clips their own label folder, and allow it in `build_dataset.py`.
- **Labels:** `Labels`, `LABELS_LITERAL` and `color_map` in `state.py`, and `class_labels` in the configs.
- **CNN:** it has one output, the gesture probability. It needs one output per class, and another loss in `cnn_trainer.py`.
- **Training:** the label check in `trainer.py`, `Trainer.predict`, and `evaluate_windows` in `evaluation.py`.
- **Predictions:** `create_predictions`, `postprocess_predictions` and `create_segments` in `utils.py`, and everything that reads their tables: label videos, ELAN files and the combined detector.

LightGBM already has one output per class, but the detector only uses the one for Gesture. All models must be trained again.

## Settings that were removed

These existed in the old training repository:

| Setting | Now | To bring it back |
|---|---|---|
| `optimizer` (CNN) | Always Adam | Add the field, and choose the optimizer in `CNNTrainer` |
| `strategy` (validation) | Always split by person | Add the field, and choose the split function in `trainer.py` |
| `min_iterations` (LightGBM) | Training can stop early at any tree | Write an early-stopping callback. LightGBM has no such setting |
| `is_unbalance` (LightGBM) | `class_weight_power` balances the classes | Only works with the objectives `binary` and `multiclassova`. Do not combine it with `class_weight_power` |
| `move_oversample_factor` (CNN) | It never had an effect | Keep the original label of each clip in the dataset, and use it in `make_train_generator` |
| `source_labels`, `move_merge_target` (LightGBM) | Move is merged into NoGesture before the dataset is made | Not needed |
| `num_features`, `num_landmarks`, `n_engineered_features`, `dataset_name` | Follow from `features.set` | Not needed |
