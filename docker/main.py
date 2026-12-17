import sys
import tqdm
import argparse
import numpy as np
from pathlib import Path

from envisionhgdetector import GestureDetector
from envisionhgdetector.features.landmarks import to_landmark_frames
from envisionhgdetector.utils import process_each_file

argparser = argparse.ArgumentParser(description='Process npz files and generate predictions.')
argparser.add_argument('--input_folder', type=str, required=True, help='Path to the input folder containing npz files.')
argparser.add_argument('--output_folder', type=str, required=True, help='Path to the output folder to save predictions and metadata.')
argparser.add_argument('--model', type=str, required=True, help='CNN or LightGBM model to use for predictions. Options: "cnn_b" or "lightgbm".')
args = argparser.parse_args()

model = args.model
if model not in ['cnn_b', 'lightgbm']:
    raise ValueError(f"Invalid model type: {model}. Please choose either 'cnn_b' or 'lightgbm'.")

# using default thresholds
detector = GestureDetector(model_type=model)

input_folder = Path(args.input_folder) 
output_folder = Path(args.output_folder) 

if not input_folder.exists():
    raise FileNotFoundError(f"Input folder {input_folder} does not exist.")

npz_files = list(input_folder.glob("*.npz"))
print(f"Found {len(npz_files)} npz files in {input_folder}.")
output_folder.mkdir(parents=True, exist_ok=True)
print(f"Output folder is set to {output_folder}.")

def process_file(file: Path) -> dict:
    file_contents = np.load(file, allow_pickle=False)
    fps = file_contents['fps'].item()  # Extract fps from the npz file
    landmarks = file_contents['world_body_landmarks']

    landmark_frames = to_landmark_frames(landmarks)
    results_df = detector.predict_labels_from_landmarks(landmark_frames, fps=fps)
    results_df.to_csv(output_folder / f"{file.stem}_predictions.csv", index=False) # save results to csv
    return {}

results = process_each_file(tqdm.tqdm(npz_files, desc="Processing npz files"), process_file, output_folder)
if any(result["error"] for result in results.values()):
    sys.exit(1)  # tells Docker that not all files were processed
