# EnvisionHGDetector: Co-speech Hand Gesture Detection Python Package
A Python package for detecting and classifying hand gestures using MediaPipe Holistic and deep learning.

<div align="center">Wim Pouw* (w.pouw@tilburguniversity.edu), Sharjeel Ahmed Shaikh* (shaikh1@uni-potsdam.de), James Trujillo, Bosco Yung, Antonio Rueda-Toicen, Gerard de Melo, Babajide Owoyele (babajide.owoyele@hpi.de)</div>
<div align="center">* Equal contribution.</div>

<div align="center">
<img src="https://raw.githubusercontent.com/WimPouw/envisionhgdetector/main/images/ex.gif" alt="Hand Gesture Detection Demo">
</div>

## Info
Please go to [UsingEnvisionHGDetector](https://envisionbox.org/embedded_UsingEnvisionHGdetector_package.html) for notebook tutorial on how to use this package. This package provides a straightforward way to detect hand gestures in a variety of videos using a combination of MediaPipe Holistic features and a pre-trained convolutional neural network (CNN) or LightGBM classifier. If you are looking to quickly isolate some gestures into ELAN, this is the package for you. Do note that annotation by human annotators will still be superior to this gesture coder.

The package performs:

* Feature extraction using MediaPipe Holistic. The current models use the body landmarks of the upper body
* Post-hoc gesture detection using a pre-trained CNN or LightGBM model, or both combined. We trained them on open gesture-annotated datasets: SAGA, SAGA++, ECOLANG, TEDM3D, MULTISIMO, GESRES and ZHUBO
* Real-time Webcam Detection: Live gesture detection with configurable parameters
* Automatic annotation of videos with gesture classifications
* Output as CSV files, ELAN files and labeled videos
* Kinematic analysis: DTW distance matrices and gesture similarity visualization
* Interactive dashboard: Explore gesture spaces and kinematic features

Currently, the detector can identify:
- Just a general hand gesture ("Gesture" vs. "NoGesture")
- Movements that are not gestures, ex: nose scratching, count as "NoGesture".

The detector expects one person per video.

## Guides

(Open on [GitHub](https://github.com/WimPouw/envisionhgdetector) if the links don't work)

- [Usage guide](envisionhgdetector/README.md): all commands and options, the Python API, the combined detector, the webcam, the advanced processing, the dashboard and every output file.
- [Moving from version 3 to version 4](MIGRATION.md): version 4 changes the API, the outputs and the models.
- [Training guide](training/README.md): train the models on your own data.
- [Development guide](DEVELOPMENT.md): change the code or add a model.

## Installation
Ensure you have Anaconda/ Miniconda installed.
```bash
conda create -n envision python=3.10
conda activate envision
pip install envisionhgdetector
```

Note: This package is CPU-only for wider compatibility and ease of use. On Macs with an Apple chip (M1 or later), see below.

<details>
<summary><b>From source, to change the code or train models</b></summary>

```bash
git clone https://github.com/WimPouw/envisionhgdetector.git
cd envisionhgdetector
conda create -n envisionhg-dev python=3.10
conda activate envisionhg-dev
pip install -e .
```

This installs TensorFlow for the CPU, which is enough for inference and the tests. Training, data preparation and the tests have their own extra requirements, see their guides. To train the CNN on a GPU, see the training guide.

</details>

<details>
<summary><b>Macs with an Apple chip</b></summary>

Macs with an Apple chip (M1 or later) need another TensorFlow package, because `tensorflow-cpu` 2.15.1 does not exist for them, so `pip install envisionhgdetector` and `pip install -e .` fail. Get the repository as in "From source", then use these commands in place of `pip install -e .`:

```bash
sed 's/tensorflow-cpu==2.15.1/tensorflow==2.15.1/' requirements.txt > /tmp/requirements-mac.txt
pip install -r /tmp/requirements-mac.txt
pip install --no-deps -e .
```

</details>

## Quick Start

### Command Line
Without writing code, for all videos in a folder:
```bash
envisionhgdetector detect path/to/videos path/to/output --label-video
```
The [usage guide](envisionhgdetector/README.md) has more details.

### Python
```python
from envisionhgdetector import GestureDetector, label_video_batch

input_folder = "path/to/videos"
output_folder = "path/to/output"

detector = GestureDetector(model_type="cnn_b")  # "cnn_b" or "lightgbm"
detector.process_folder(input_folder, output_folder)

# Optional: create videos with the labels and confidence graphs
label_video_batch(input_folder, output_folder)
```

This processes all `.mp4` files in the input folder and its subfolders. The [usage guide](envisionhgdetector/README.md#python) shows how to change the thresholds, combine both models, use the webcam, compare the gestures and open the dashboard.

## Features

<details>
<summary><b>CNN (92 features)</b></summary>

The World landmarks from MediaPipe: x, y, z and visibility of 23 points on the upper body, on windows of 25 frames.

</details>

<details>
<summary><b>LightGBM (100 features)</b></summary>

Computed from the World landmarks, on windows of 5 frames:
- Key joint positions (shoulders, elbows, wrists)
- Velocities
- Movement ranges and patterns
- Index, Thumb, and Pinky Finger Distances and Positions
- Visibility Scores
- Symmetry Features
- Smoothness... and more

</details>

## Output

The detector saves all results in the output folder, with one folder per video:

```text
output_folder/
  2026-12-20_15-30-00.log
  videos/
    video_name/
      inference/
        video_name_predictions.csv
        video_name_segments.csv
        video_name_features.npy
        video_name_elan.eaf
      postprocessing/
        video_name_labeled.mp4
        segments/
          segment_name/
  analysis/
    dtw_distances.npy
    kinematic_features.csv
    gesture_visualization.csv
```

> **Use a new output folder for every run.** Running the detector again with the same output folder, for example with another model or other thresholds, overwrites the earlier results without a warning. Gesture clips of the earlier run stay in `segments/`, so they can end up in the comparison of the gestures.

The [usage guide](envisionhgdetector/README.md#output-files) describes every file and its columns.

## Technical Background

The package builds on previous work in gesture detection, particularly focused on using MediaPipe Holistic for comprehensive feature extraction. The CNN model is designed to handle complex temporal patterns in the extracted features.

## Citation

### Paper
Pouw, W., Shaikh, S. A., Trujillo, J., Yung, B., Rueda-Toicen, A., de Melo, G., & Owoyele, B. (2026). EnvisionHGdetector: A Computational Framework for Co-Speech Gesture Detection, Kinematic Analysis, and Interactive Visualization. PsyArXiv preprint. https://doi.org/10.31234/osf.io/psg5f_v2 ([OSF page](https://osf.io/preprints/psyarxiv/psg5f_v2))

### Software
If you use this package, please cite:

Pouw, W., Shaikh, S., Trujillo, J., Yung, B., Rueda-Toicen, A., de Melo, G., Owoyele, B. (2026). EnvisionHGDetector: Co-speech Hand Gesture Detection Python Package (Version 3.04) [Computer software]. https://pypi.org/project/envisionhgdetector/

<details>
<summary><b>Datasets</b></summary>

- Lücking et al. (2010). The Bielefeld Speech and Gesture Alignment Corpus (SaGA). LREC 2010.
- Kucherenko et al. (2022). SaGA++ speech-gesture dataset extension (Version 1.00) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.6546229
- Kucherenko et al. (2022). Multimodal analysis of the predictability of hand-gesture properties. AAMAS 2022.
- Gu et al. (2025). The ECOLANG Multimodal Corpus. Scientific Data.
- Koutsombogera & Vogel (2017). The MULTISIMO Multimodal Corpus. ICMI.
- Bao et al. (2024). Editable Co-Speech Gesture Synthesis. Electronics.
- Rohrer, P. (2022). TED M3D Labeling System. Dissertation.
- Hensel, et al. (2025). A richly annotated dataset of co-speech hand gestures across diverse speaker contexts. Scientific Data.

</details>

<details>
<summary><b>Methods</b></summary>

- Lugaresi et al. (2019). MediaPipe: A Framework for Perception Pipelines. arXiv.
- Trujillo et al. (2019). Markerless Analysis of Kinematic Features. Behavior Research Methods.
- Pouw & Dixon (2020). Gesture Networks with DTW. Discourse Processes.

</details>

<details>
<summary><b>Additional Citations</b></summary>

Adapted CNN Training and inference code:
* Pouw, W. (2024). EnvisionBOX modules for social signal processing (Version 1.0.0) [Computer software]. https://github.com/WimPouw/envisionBOX_modulesWP

Original Noddingpigeon Training code:
* Yung, B. (2022). Nodding Pigeon (Version 0.6.0) [Computer software]. https://github.com/bhky/nodding-pigeon

Some code we reused for creating ELAN files came from Cravotta et al., 2022:
* Ienaga, N., Cravotta, A., Terayama, K., Scotney, B. W., Saito, H., & Busa, M. G. (2022). Semi-automation of gesture annotation by machine learning and human collaboration. Language Resources and Evaluation, 56(3), 673-700.

</details>

## Contributing
Feel free to help improve this code. As this is primarily aimed at making automatic gesture detection easily accessible for research purposes, contributions focusing on usability and reliability are especially welcome (happy to collaborate, just reach out to w.pouw@tilburguniversity.edu).
