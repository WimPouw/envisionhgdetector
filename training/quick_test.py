"""Check if training works on this computer, in about a minute. Uses random data and does not log to W&B.

Trains every model for a moment and loads the result in GestureDetector. The scores mean nothing.

Run from the repository folder:
    python training/quick_test.py
"""

import tempfile
from pathlib import Path

from envision_training.trainer import train_cv, train_final
from generate_mock_data import generate_mock_dataset
from train import CONFIGS_DIR, TRAINERS, load_config

from envisionhgdetector import GestureDetector
from envisionhgdetector.default_config import DEFAULT_CONFIGS


def main():
    with tempfile.TemporaryDirectory() as folder:
        npz_path = Path(folder) / "mock_data.npz"
        generate_mock_dataset(npz_path)
        for model_name, trainer_class in TRAINERS.items():
            config = load_config(model_name, CONFIGS_DIR / f"{model_name}.yaml", npz_path, quick=True)
            train_cv(trainer_class, config, Path(folder) / model_name / "cv", use_wandb=False)

            final_folder = Path(folder) / model_name / "final"
            train_final(trainer_class, config, final_folder, use_wandb=False)
            weights_path = next(path for path in final_folder.iterdir() if path.name.startswith("best_") and path.suffix != ".yaml")
            GestureDetector(model_name, final_folder / DEFAULT_CONFIGS[model_name], weights_path)
    print(f"\nQuick test passed for {', '.join(TRAINERS)}.")


if __name__ == "__main__":
    main()
