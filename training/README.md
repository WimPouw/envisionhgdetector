# Training

Scripts to train the gesture models of `envisionhgdetector`. They are not part of the published package, but use its code, so a model gets the same features in training and in inference.

Run all commands from the repository folder.

## Step by step

1. **Set up** the environment and W&B ([Setup](#setup)).
2. **Test the code** on random data, without a dataset or W&B:
   ```bash
   python training/quick_test.py
   ```
3. **Build the dataset** from the clip files ([Data](#data)). The input folder looks like this:
   ```text
   INPUT_FOLDER/
   ├── Gesture/      one .npz file per clip
   └── NoGesture/
   ```
   ```bash
   python training/build_dataset.py INPUT_FOLDER NPZ_PATH.npz
   ```
4. **Test on the real dataset and W&B** with a very short run (2 folds), logged to a separate W&B project `test`. Check that the run appears on wandb.ai with its metrics:
   ```bash
   python training/train.py --model lightgbm --mode cv --quick --project test --npz-path NPZ_PATH
   ```
5. **Test a sweep** the same way. It should start a sweep in the project `test` and finish one short run per feature set:
   ```bash
   python training/train.py --model lightgbm --mode sweep --config training/configs/compare_features_lightgbm.yaml --quick --project test --npz-path NPZ_PATH
   ```
6. **Compare the feature sets** ([Compare feature sets](#compare-feature-sets)). Each command runs one cross-validation per feature set: 3 for LightGBM, 2 for the CNN.
   ```bash
   OMP_NUM_THREADS=8 python training/train.py --model lightgbm --mode sweep \
     --config training/configs/compare_features_lightgbm.yaml \
     --npz-path NPZ_PATH \
     --output-dir output/compare_features_lightgbm
   python training/train.py --model cnn_b --mode sweep \
     --config training/configs/compare_features_cnn_b.yaml \
     --npz-path NPZ_PATH \
     --output-dir output/compare_features_cnn_b
   ```
   - `OMP_NUM_THREADS=8` sets an environment variable for this one command only, and limits LightGBM to 8 threads, which is about 8 processor cores. Without it LightGBM uses all cores. Choose a number that leaves room for others on a shared computer.
   - The CNN uses every GPU it can see. On a shared computer, first run `export CUDA_VISIBLE_DEVICES=0` with the number of your booked GPU (`nvidia-smi` lists them); it holds for the rest of the terminal session. `export CUDA_VISIBLE_DEVICES=` (empty) trains on the CPU. The GPU setup is under [GPU](#gpu).
   - Every run of a sweep gets its own folder inside `--output-dir`, named after its W&B run id. A separate folder per sweep keeps the results of different sweeps apart.
7. **Search for the best settings.** Put the best feature set in `features: set:` of the model's config file, then run the sweep, test the settings on other people and train the final model ([From sweep to released model](#from-sweep-to-released-model)).

Add your own runs as you like: copy a config file, change it, and give it with `--config`.

## Setup

[Install from source](../README.md#installation), then install W&B, which logs the training runs:

```bash
pip install -r training/requirements.txt
wandb login
```

Without a W&B account, add `--no-wandb` to the training commands. Only sweeps need W&B.

<details>
<summary>Keep the W&B files off a small drive</summary>

W&B keeps a local copy of every run in the folder `wandb` inside `--output-dir`. It also uses a cache (`~/.cache/wandb`) and a folder for files to upload (`~/.local/share/wandb`). To keep those off a small drive:

```bash
export WANDB_CACHE_DIR=/big/drive/wandb_cache
export WANDB_DATA_DIR=/big/drive/wandb_data
```

</details>

### GPU

Only needed to train the CNN faster, and only for NVIDIA GPUs. The [installation from source](../README.md#installation) installs TensorFlow for the CPU.

<details>
<summary>Linux</summary>

After `pip install -e .`, swap the CPU TensorFlow for the GPU one:

```bash
pip uninstall -y tensorflow-cpu
pip install "tensorflow[and-cuda]==2.15.1"
```

`pip check` then reports that `tensorflow-cpu` is missing. That is expected.

</details>

<details>
<summary>Windows</summary>

TensorFlow 2.15 cannot use the GPU in Windows itself, only in WSL2 (Linux inside Windows).

1. In PowerShell as administrator, run `wsl --install`, and restart the computer.
2. Install the NVIDIA driver in Windows, not in WSL2.
3. Open Ubuntu from the Start menu, install Conda and get the repository there, and follow the Linux steps.

</details>

Macs have no NVIDIA GPU, so training runs on the CPU there.

To check if TensorFlow finds the GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Quick test

```bash
python training/quick_test.py
```

This trains both models for a moment on random data and loads the results, to see if everything works. It needs no dataset and no W&B account.

## Data

The models are trained on one `.npz` file with the landmarks of all clips. It is not in git. By default, training uses `data/world_landmarks_v1.npz`. To use another file, add `--npz-path` to the training command.

To make a new one from the files of single clips:

```bash
python training/build_dataset.py INPUT_FOLDER NPZ_PATH
```

`INPUT_FOLDER` has the folders `Gesture` and `NoGesture`, with one `.npz` file per clip. Each file needs:

- `world_body_landmarks`: the MediaPipe pose world landmarks, with shape (frames, 33, 4)
- `video_name`, `corpus`, `speaker`, `clip_id`, `category`, `subtype`, `fps`, `frame_width`, `frame_height`

<details>
<summary>The annotated time of every clip (<code>--clips-info</code>)</summary>

To give every clip its annotated time, without the padding of the clips, add the folder with the clips info files of [data_preparation](../data_preparation/README.md). Older clips info files have no `padded_start`. For their clips the padding is estimated with `--padding`, the padding the pipeline used (`padding` in its config, 1 second by default). The script prints the names of these files, and the clips get `padding_estimated: True` in their metadata. The annotated time is counted from the start of the clip, which the pipeline's rule gives exactly, so only the check of the clip length below is left out for these clips. Most clips have the full padding before and after the gesture; a clip has less only where it is cut off by the start or the end of its video, and there the estimated padding is too long:

```bash
python training/build_dataset.py INPUT_FOLDER NPZ_PATH --clips-info CLIPS_INFO_FOLDER --padding 1.0
```

The script prints how well the length of the clips fits the clips info, and warns about clips that end before their annotated time.

</details>

<details>
<summary>Good to know</summary>

Good to know:

- Use a new version number when the clips change. An existing file is never overwritten.
- Use only the training part of the split of [data_preparation](../data_preparation/README.md). Its test part is for the final evaluation.
- Movements that are not gestures ("Move") must already be in `NoGesture`.
- A new corpus must be added to `CORPORA` in [data.py](envision_training/data.py). First check if one person can have several speaker names in it, see `get_person`.
- Only open `.npz` files from people you trust: loading them can run hidden code.

</details>

## Train a model

```bash
python training/train.py --model cnn_b --mode cv
```

`--model` is `cnn_b` or `lightgbm`. `--mode` is one of:

| Mode | What it does | Use it to |
|---|---|---|
| `cv` | Cross-validation: trains once per fold, and validates on people who are not in the training part | compare settings |
| `sweep` | Runs `cv` many times with different settings, chosen by W&B | find better settings |
| `holdout` | Trains on part of the people and tests on the others. A third group decides when to stop early | estimate how well the model does on new people |
| `final` | Trains on all clips, without validation | make the model for inference |

<details>
<summary>Other options</summary>

Other options:

| Option | Meaning |
|---|---|
| `--config` | Config file. Default: `training/configs/<model>.yaml` |
| `--npz-path` | Training dataset. Default: `npz_path` in the config file |
| `--output-dir` | Where to save the results. Default: a new folder in `output/` |
| `--quick` | Very short training, to test if everything works |
| `--no-wandb` | Do not log to W&B |
| `--project` | W&B project. Default: `envisionhg-cnn` or `envisionhg-lgbm` |
| `--sweep-count` | Number of sweep runs. Default: 50 |

</details>

### Windows inside the annotated time

Every window of a clip gets the label of the clip, also the windows in the padding before and after the gesture. `windows` in the `data` section of the config chooses the windows to use:

- `all`: every window of the clip. The shipped models were trained like this.
- `annotated`: only windows whose deciding frame is inside the annotated time: for LightGBM the last frame (at inference, a window's result goes to its last frame), for the CNN the middle frame. The rest of the window can be in the padding. This needs a dataset made with `--clips-info`, see [Data](#data).

The choice is used for training, for early stopping and for the reported metrics, for Gesture and NoGesture clips alike. The run prints how many windows are chosen, and how many clips have none.

<details>
<summary>Note on videos of 29.97 and 23.976 fps</summary>

Note: the time of a frame comes from the `fps` of the clip. Videos of 29.97 and 23.976 fps have it saved as 29 and 23 (Ecolang, GESRES and some TedM3D videos), so for their clips the annotated time starts and ends about 1 frame per second of clip too early.

</details>

## Compare feature sets

To see which input works best, for example with or without the visibility scores, run a sweep with the file for the model. It uses the settings of the shipped model, and trains one cross-validation per feature set:

```bash
python training/train.py --model lightgbm --mode sweep --config training/configs/compare_features_lightgbm.yaml
python training/train.py --model cnn_b --mode sweep --config training/configs/compare_features_cnn_b.yaml
```

<details>
<summary>With or without the windows in the padding</summary>

To see if leaving out the windows in the padding helps (see [Windows inside the annotated time](#windows-inside-the-annotated-time)), run the sweep that trains one cross-validation with `windows: all` and one with `windows: annotated`, while keeping other parameters constant. It needs a dataset made with `--clips-info`. Compare the two runs on `mean_annotated_balanced_accuracy`, the score on the windows inside the annotated time:

```bash
python training/train.py --model lightgbm --mode sweep --config training/configs/compare_windows_lightgbm.yaml
python training/train.py --model cnn_b --mode sweep --config training/configs/compare_windows_cnn_b.yaml
```

</details>

<details>
<summary>Leave one corpus out of training</summary>

To see which corpus hurts the most, leave one corpus out of the training part with `exclude_corpora` in the `data` section, for example `exclude_corpora: [SAGA]`. The validation clips stay the same, so the runs can be compared. The sweep below trains one cross-validation with every corpus, and one without each corpus, with the settings of [best_lightgbm.yaml](configs/best_lightgbm.yaml). Compare the scores per corpus (see [Results](#results)) of the other corpora with the run that leaves none out. `exclude_corpora` works for both models; the sweep is for LightGBM, which is faster:

```bash
OMP_NUM_THREADS=8 python training/train.py --model lightgbm --mode sweep --config training/configs/compare_corpora_lightgbm.yaml --npz-path <dataset made with --clips-info>
```

</details>

A config file from before a setting existed, such as one a run saved, still loads: the setting gets the value that training used before (`windows: all`, `exclude_corpora: []`), with a warning.

## From sweep to released model

1. **Search for settings.** The sweep optimises the balanced accuracy, averaged over the folds. The values to try are in the `sweep` section of the config.
   ```bash
   python training/train.py --model cnn_b --mode sweep
   ```
2. **Save the settings of the best run.** The three names are in the address of the sweep page: `https://wandb.ai/ENTITY/PROJECT/sweeps/SWEEP_ID`.
   ```bash
   python training/get_best_config.py --model cnn_b --sweep ENTITY/PROJECT/SWEEP_ID --output output/best_cnn_b.yaml
   ```
3. **Test these settings on other people.**
   ```bash
   python training/train.py --model cnn_b --mode holdout --config output/best_cnn_b.yaml
   ```
4. **Train on all clips.** There is no early stopping here: the model trains for all `epochs` (CNN) or `n_estimators` (LightGBM). If the runs in step 3 stopped much sooner, lower that value in the config first. `results.json` has `epochs_trained` or `n_trees`. Both include the last epochs or rounds without improvement, and LightGBM makes two trees per round, so divide `n_trees` by 2.
   ```bash
   python training/train.py --model cnn_b --mode final --config output/best_cnn_b.yaml --output-dir output/final_cnn_b
   ```
5. **Try the model on a video.** Always use the weights together with the config file from the same folder.
   ```python
   from envisionhgdetector import GestureDetector

   detector = GestureDetector(
       "cnn_b",
       config_path="output/final_cnn_b/best_cnn_b_config.yaml",
       weights_path="output/final_cnn_b/best_cnn_b.h5",
   )
   detector.process_video("video.mp4", "output/test")
   ```
6. **Ship it with the package.** Copy both files to `envisionhgdetector/pre_built_models/`. For LightGBM, also change `best_lightgbm.pkl` to `best_lightgbm.json` in `DEFAULT_WEIGHTS` in [default_config.py](../envisionhgdetector/default_config.py), because the model now shipped still has the old file format.
7. **Publish a new version of the package.**

   <details>
   <summary>Update the files, build and upload</summary>

   Update these files first:
   - `setup.py`: `version`. Also `__version__` in `envisionhgdetector/__init__.py`, which must be the same.
   - `CITATION.cff`: `version` and `date-released`.
   - `MANIFEST.in`: the model files and folders that the package must contain.

   Then build and upload, from the repository folder, in a clean environment with `wheel` and `twine` installed (`pip install wheel twine`):

   ```bash
   conda activate envision_test
   rm -rf build dist          # otherwise older builds are uploaded too
   python setup.py bdist_wheel
   twine upload dist/*
   ```

   `twine` asks for a PyPI API token: create one in your PyPI account settings.

   </details>

## Results

| File | Content |
|---|---|
| `best_cnn_b.h5` or `best_lightgbm.json` | The model |
| `best_cnn_b_config.yaml` or `best_lgbm_config.yaml` | Its settings. `provenance` says how it was trained: computer, versions, git commit, and the name and hash of the dataset |
| `results.json` | The metrics. After `final`, only facts about the training |
| `training_history.csv` (CNN) | The loss per epoch |
| `feature_importance.csv` (LightGBM) | How much each feature contributes |

With `cv`, every fold has its own folder, and the `results.json` above them has the mean and standard deviation over the folds.

The metrics count windows, not clips or gestures:

- `balanced_accuracy`: the mean of the accuracy on Gesture and on NoGesture windows. A window counts as Gesture from a probability of `eval_threshold`.
- `roc_auc`: how well the probabilities separate the two classes, without a threshold.

<details>
<summary>Metrics on all windows, on the annotated time, and per corpus</summary>

The metrics without a prefix use the windows that `windows` in the config chooses, see [Windows inside the annotated time](#windows-inside-the-annotated-time). The same metrics are also given for all windows, with the prefix `all_` (for example `all_balanced_accuracy`), and, if every clip has an annotated time, for the windows inside it, with the prefix `annotated_`. To compare a run with `all` and a run with `annotated`, use the same prefix in both, for example `mean_annotated_balanced_accuracy`.

The same metrics are given for the clips of every corpus, for example `corpus_SAGA_annotated_balanced_accuracy`, with the number of clips as `corpus_SAGA_n_clips`. A corpus has no score in a fold where none of its people are in the validation part, or where its clips have only one label. The summary then averages over the other folds, and `corpus_SAGA_n_folds` says over how many. ZHUBO shows one person, so it is only used for training and has no score.

</details>

## How people are split

A person is never in both the training and the validation or test part. Some corpora have one person under several names, for example `V9` in SAGA and `V9K2` in SAGAplus. `get_person` in [data.py](envision_training/data.py) has these rules.

All clips of ZHUBO show the same person, so they are only used for training.


## Moving from the old training repository

These settings existed in the old `envisionhg-training` (owner: Babajide Owoyele) repository, and are gone:

<details>
<summary>Removed settings, and how to bring them back</summary>

| Setting | Now | To bring it back |
|---|---|---|
| `optimizer` (CNN) | Always Adam | Add the field, and choose the optimizer in `CNNTrainer` |
| `strategy` (validation) | Always split by person | Add the field, and choose the split function in `trainer.py` |
| `min_iterations` (LightGBM) | Training can stop early at any tree | Write an early-stopping callback. LightGBM has no such setting |
| `is_unbalance` (LightGBM) | `class_weight_power` balances the classes | Only works with the objectives `binary` and `multiclassova`. Do not combine it with `class_weight_power` |
| `move_oversample_factor` (CNN) | It never had an effect | Keep the original label of each clip in the dataset, and use it in `make_train_generator` |
| `source_labels`, `move_merge_target` (LightGBM) | Move is merged into NoGesture before the dataset is made | Not needed |
| `num_features`, `num_landmarks`, `n_engineered_features`, `dataset_name` | Follow from `features.set` | Not needed |

</details>
