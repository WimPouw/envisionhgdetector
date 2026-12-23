# EnvisionHGDetector: Co-speech Hand Gesture Detection Python Package
A Python package for detecting and classifying hand gestures using MediaPipe Holistic and deep learning.

<div align="center">Wim Pouw* (w.pouw@tilburguniversity.edu), Sharjeel Ahmed Shaikh* (shaikh1@uni-potsdam.de), James Trujillo, Bosco Yung, Antonio Rueda-Toicen, Gerard de Melo, Babajide Owoyele (babajide.owoyele@hpi.de)</div>
<div align="center">* Equal contribution.</div>

<div align="center">
<img src="images/ex.gif" alt="Hand Gesture Detection Demo">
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
- Movements that are not gestures, ex: nose scratching, count as "NoGesture". Earlier versions had a separate and less reliable category for them ("Move").

The detector expects one person per video.

## Usage

For installation, CLI commands, and Python examples, see the [package usage guide](envisionhgdetector/README.md).

## Training and development

- To train the models on your own data, see the [training guide](training/README.md).
- To change the code or add a model, see the [development guide](DEVELOPMENT.md).

## Installation
Consider creating a conda environment first.
```bash
conda create -n envision python=3.10
conda activate envision
pip install envisionhgdetector
```
Otherwise install like this (Note: Ensure python = 3.10)
```bash
pip install envisionhgdetector
```

Note: This package is CPU-only for wider compatibility and ease of use. On Macs with an Apple chip (M1 or later), follow the [Mac steps](DEVELOPMENT.md#gpu) in the development guide.

## Quick Start

### Command Line
Without writing code, for all videos in a folder:
```bash
envisionhgdetector detect path/to/videos path/to/output --label-video
```
See the [package usage guide](envisionhgdetector/README.md#command-line-interface) for the other commands: `webcam` and `compare`.

### Python

Set your folders once. The examples below use them:
```python
input_folder = "path/to/videos"
output_folder = "path/to/output"
```

### Batch Video Processing
```python
from envisionhgdetector import GestureDetector, label_video_batch
from envisionhgdetector.config_schema import Thresholds

# Initialize detector with model selection
detector = GestureDetector(
    model_type="cnn_b",          # "cnn_b" or "lightgbm"
    thresholds=Thresholds(       # optional, these are the default values
        gesture_threshold=0.5,   # Gesture probability from which a frame counts as a gesture
        min_gap_s=0.3,           # Merge gaps smaller than this
        min_length_s=0.5         # Minimum gesture duration
    )
)

# Process multiple videos
detector.process_folder(input_folder, output_folder)

# Optional: create videos with the labels and confidence graphs
label_video_batch(input_folder, output_folder)
```

This processes all `.mp4` files in the input folder. Give every video a different file name, also in subfolders, because the results are saved under that name.

To combine both models, use `CombinedGestureDetector`, see the [package usage guide](envisionhgdetector/README.md#combined-detector).

### Real-time Webcam Detection
```python
from envisionhgdetector import RealtimeGestureDetector

# Initialize real-time detector
detector = RealtimeGestureDetector(
    confidence_threshold=0.2,  # Applied during detection
    min_gap_s=0.3,             # Applied post-hoc
    min_length_s=0.5           # Applied post-hoc
)

# Process webcam feed
raw_results, segments = detector.process_webcam(
    duration=None,                # Unlimited (press 'q' to quit)
    save_video=True,              # Save annotated video
    create_gesture_segments=True  # Create refined gesture segments
)

# Analyze previous sessions
detector.load_and_analyze_session("output_realtime/session_20240621_143022/")
```

### Advanced Processing

Run this after the batch processing above:
```python
from envisionhgdetector import PostProcessing

post = PostProcessing(output_folder)

# Step 1: Cut videos by detected segments
post.cut_by_segments_batch(videos_folder=input_folder)

# Step 2: Retrack gestures with world landmarks
post.extract_pose_from_videos_batch()

# Step 3: Compute DTW distances and kinematic features
distances, gesture_names, kinematic_features = post.compute_gesture_kinematics_dtw()
```

### Interactive Dashboard

The [dashboard](envisionhgdetector/dashboard/README.md) shows the results of the advanced processing in your browser. Nothing is uploaded. Download this repository, then open it in one of two ways:

- **Directly:** double-click `envisionhgdetector/dashboard/dashboard.html`. On Windows, this opens it in your default browser.
- **With a local server:** Chrome and Edge can then remember your folder for the next time. Run this in the repository folder, and open http://localhost:8000/dashboard.html:
  ```bash
  python -m http.server 8000 --bind 127.0.0.1 --directory envisionhgdetector/dashboard
  ```

Then choose your output folder.

## Features 

<details>
<summary><b>CNN (41, 61, 92)</b></summary>

There are 3 feature sets. The current model uses **World**, on windows of 25 frames (about 1 second):
- Basic: 41 -> 29 + 6 visibility + 6 movement-distinguishing features
- Extended: 61 -> 41 + 20 hand shape features
- World: 92 -> World landmarks from MediaPipe: [x, y, z, visibility] of 23 points on the upper body

Basic and Extended cannot be selected at the moment. Their 29 engineered features use pose data from MediaPipe Holistic, including:
- Head rotations
- Hand positions and movements
- Body landmark distances
- Normalized feature metrics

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

<details>
<summary><b>Batch Video Processing Output</b></summary>

`GestureDetector.process_folder()` generates the following files for each video in `inference/`:

1. **Prediction Data**
   - `video_name_predictions.csv` - Frame-by-frame predictions with confidence scores
   - `video_name_segments.csv` - Refined gesture segments after post-processing
   - `video_name_features.npy` - Extracted feature arrays for further analysis, with one row per video frame (`NaN` for frames without features)

2. **Annotation Files**
   - `video_name_elan.eaf` - ELAN annotation file with time-aligned segments
   - Useful for manual verification, research, and integration with ELAN software

It also writes a log file per run, which lists the videos that worked and those that failed.

`label_video_batch()` adds the visual output in `postprocessing/`:

3. **Visual Output**
   - `video_name_labeled.mp4` - Processed video with gesture annotations and confidence graphs
   - Useful for quick verification of detection quality

</details>

<details>
<summary><b>Advanced Analysis Pipeline Output</b></summary>

The advanced processing creates additional outputs:

4. **Gesture Segments** (`videos/video_name/postprocessing/segments/`)
   - One folder for each detected gesture, with its video clip and features
   - Format: `video_name_segment_N_Gesture_start_end.mp4`

5. **Retracked Data** (in the same folder as the clip)
   - `*_tracked.mp4` - Clip with the detected body landmarks drawn on it
   - `*_world_landmarks.npy` and `*_image_landmarks.npy` - 3D world coordinates and image coordinates
   - `*_world_visibility_scores.npy` and `*_image_visibility_scores.npy` - Landmark visibility scores

6. **Kinematic Analysis** (`analysis/`)
   - `dtw_distances.npy` - Dynamic Time Warping distance matrix between all gestures
   - `kinematic_features.csv` - Comprehensive kinematic metrics per gesture
     - Number of submovements, peak speeds, accelerations
     - Spatial features (McNeillian space usage, volume, height)
     - Temporal features (duration, holds)
   - `gesture_visualization.csv` - UMAP projection of DTW distances for the dashboard

7. **Interactive Dashboard**
   - Explore the gesture similarity space, see [above](#interactive-dashboard)
   - Click gestures to view videos and kinematic features
   - Visualizes gesture relationships and feature distributions

</details>

<details>
<summary><b>Real-time Webcam Processing Output</b></summary>

When using `RealtimeGestureDetector.process_webcam()`, outputs are organized in timestamped session folders:

**Session Structure** (`output_realtime/session_YYYYMMDD_HHMMSS/`):

1. **Raw Detection Data**
   - `raw_frame_results.csv` - Frame-by-frame detection results during recording
   - Contains predictions, confidence scores, and timestamps

2. **Processed Segments** (if gestures were found)
   - `gesture_segments.csv` - Refined segments after applying gap and length filters
   - `gesture_segments.eaf` - ELAN annotation file for the session, if the video was saved

3. **Session Recording**
   - `webcam_session.mp4` - Annotated video of the entire session
   - Shows real-time detection with overlay information

4. **Session Metadata**
   - `session_summary.csv` - Complete session parameters and statistics
   - `session_summary_detailed.csv` - The same, with one row per gesture

</details>

<details>
<summary><b>File Format Details</b></summary>

**CSV Prediction Files** contain one row per video frame:
- `frame_index`, `timestamp` - Position in the video, in frames and in seconds
- `prediction` - Final label, after merging gaps and removing short gestures
- `raw_prediction` - Label of the model, before that step
- `confidence` - Probability of the label in `prediction`
- `gesture_confidence`, `no_gesture_confidence` - Probability of each label
- `prediction_available` - `False` if there is no result for this frame, ex: because no person was found. It then counts as NoGesture

**Segment Files** contain:
- `start_time`, `end_time` - Segment boundaries in seconds
- `start_frame_idx`, `end_frame_idx` - Segment boundaries in frames
- `duration` - Segment length in seconds
- `prediction` - Gesture classification
- `segment_idx` - Number of the segment in the video

**Kinematic Features** include:
- Spatial metrics: gesture space usage, volume, height
- Temporal metrics: duration, holds, submovement counts. `duration`, `hold_time` and `hold_avg_duration` are in seconds
- Dynamic metrics: peak speeds, accelerations, jerk values

All outputs are designed for integration with research workflows, ELAN annotation software, and further analysis pipelines.

</details>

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
