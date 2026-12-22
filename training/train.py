"""Train a gesture model.

Run from the repository folder:
    python training/train.py --model cnn_b --mode cv            # cross-validation
    python training/train.py --model cnn_b --mode holdout       # train and test on different speakers
    python training/train.py --model cnn_b --mode final         # train on all clips, for use in inference
    python training/train.py --model cnn_b --mode sweep         # search for better settings with W&B

Runs are logged to W&B, unless --no-wandb is given. Run quick_test.py first to see if everything works.
"""

import argparse
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from envision_training.cnn_trainer import CNNTrainer
from envision_training.lgbm_trainer import LGBMTrainer
from envision_training.reproducibility import get_run_info
from envision_training.trainer import Config, train_cv, train_final, train_holdout

from envisionhgdetector.default_config import CONFIG_CLASSES
from envisionhgdetector.state import VALID_MODEL_NAMES, ModelNames

CONFIGS_DIR = Path(__file__).parent / "configs"
TRAINERS = {ModelNames.CNN_B: CNNTrainer, ModelNames.LIGHTGBM: LGBMTrainer}
WANDB_PROJECTS = {ModelNames.CNN_B: "envisionhg-cnn", ModelNames.LIGHTGBM: "envisionhg-lgbm"}


def load_config(model_name: str, path: Path, npz_path: Optional[Path], quick: bool) -> Config:
    """Load a config file. npz_path replaces the dataset in the file, unless it is None."""
    config = CONFIG_CLASSES[model_name][0].from_yaml(path)
    if npz_path is not None:
        config.data = replace(config.data, npz_path=str(npz_path))
    if quick:
        config.validation = replace(config.validation, n_folds=2)
        if model_name == ModelNames.CNN_B:
            config.training = replace(config.training, epochs=2, steps_per_epoch=10)
        else:
            config.model = replace(config.model, n_estimators=10)
    return config


def describe_run(config: Config) -> Dict[str, Any]:
    """Return what W&B stores about a run. get_best_config.py reads it.

    The settings have their own key, because W&B does not let a sweep run add to the sections
    that the sweep has values for.
    """
    return {"settings": config.to_dict(), "environment": get_run_info(config.data.npz_path)}


def run_sweep(args: argparse.Namespace, config_path: Path, run_name: str, output_dir: Path) -> None:
    import wandb

    sweep = load_config(args.model, config_path, args.npz_path, args.quick).sweep
    if sweep is None:
        raise ValueError(f"{config_path} has no sweep section.")
    sweep_id = wandb.sweep({**sweep, "name": run_name}, project=args.project)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(output_dir)  # wandb.agent writes the settings of each run here, not in the current folder

    def run_trial():
        with wandb.init(dir=output_dir) as run:  # W&B writes its files in output_dir/wandb
            config = load_config(args.model, config_path, args.npz_path, args.quick)  # again, so no values of the previous run are left
            config.apply_sweep_values(dict(run.config))
            run.config.update(describe_run(config))
            train_cv(TRAINERS[args.model], config, output_dir / run.id, use_wandb=True)

    wandb.agent(sweep_id, function=run_trial, count=args.sweep_count, project=args.project)


def main():
    parser = argparse.ArgumentParser(description="Train a gesture model.")
    parser.add_argument("--model", choices=VALID_MODEL_NAMES, required=True)
    parser.add_argument("--mode", choices=["cv", "holdout", "final", "sweep"], required=True)
    parser.add_argument("--config", type=Path, help="Config file (default: the file of the model in training/configs)")
    parser.add_argument("--npz-path", type=Path, help="Training dataset (default: npz_path in the config file)")
    parser.add_argument("--output-dir", type=Path, help="Where to save the results (default: a new folder in output/)")
    parser.add_argument("--quick", action="store_true", help="Test run: 2 folds and very short training")
    parser.add_argument("--no-wandb", action="store_true", help="Do not log to W&B")
    parser.add_argument("--project", help="W&B project (default: one project per model)")
    parser.add_argument("--sweep-count", type=int, default=50, help="Number of sweep runs (default: 50)")
    args = parser.parse_args()
    if args.mode == "sweep" and args.no_wandb:
        parser.error("--mode sweep needs W&B.")

    args.project = args.project or WANDB_PROJECTS[args.model]
    config_path = args.config or CONFIGS_DIR / f"{args.model}.yaml"
    run_name = f"{args.model}-{args.mode}-{datetime.now():%Y%m%d_%H%M%S}"
    output_dir = args.output_dir or Path("output") / run_name

    if args.mode == "sweep":
        run_sweep(args, config_path, run_name, output_dir)
        return

    config = load_config(args.model, config_path, args.npz_path, args.quick)
    if not args.no_wandb:
        import wandb
        output_dir.mkdir(parents=True, exist_ok=True)
        wandb.init(project=args.project, name=run_name, config=describe_run(config), dir=output_dir)  # W&B writes its files in output_dir/wandb

    train = {"cv": train_cv, "holdout": train_holdout, "final": train_final}[args.mode]
    results = train(TRAINERS[args.model], config, output_dir, use_wandb=not args.no_wandb)

    if results is not None:
        print("\n" + "=" * 70)
        print(f"RESULTS ({args.mode}), saved in {output_dir}")
        print("=" * 70)
        for key, value in sorted(results.items()):
            print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    if not args.no_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
