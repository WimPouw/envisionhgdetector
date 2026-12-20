"""Save the settings of the best run of a W&B sweep as a config file, for train.py --mode final.

Run from the repository folder:
    python training/get_best_config.py --model cnn_b --sweep ENTITY/PROJECT/SWEEP_ID --output best_cnn_b.yaml

ENTITY, PROJECT and SWEEP_ID are in the address of the sweep page:
    https://wandb.ai/ENTITY/PROJECT/sweeps/SWEEP_ID
Only works for sweeps started with train.py.
"""

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from envisionhgdetector.default_config import CONFIG_CLASSES
from envisionhgdetector.state import VALID_MODEL_NAMES


def save_config(model_name: str, run_config: Dict[str, Any], run_path: str, output_path: Path) -> None:
    """Write the config file of a run. run_config is what describe_run in train.py stored."""
    if "settings" not in run_config:
        raise ValueError(f"Run {run_path} has no settings. Was its sweep started with train.py?")
    content = {**run_config["settings"], "provenance": {"wandb_run": run_path, **run_config["environment"]}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(content, sort_keys=False))
    CONFIG_CLASSES[model_name][0].from_yaml(output_path)  # raises an error if train.py could not read it


def main():
    parser = argparse.ArgumentParser(description="Save the settings of the best run of a W&B sweep.")
    parser.add_argument("--model", choices=VALID_MODEL_NAMES, required=True)
    parser.add_argument("--sweep", required=True, help="ENTITY/PROJECT/SWEEP_ID")
    parser.add_argument("--output", type=Path, required=True, help="Config file to write")
    args = parser.parse_args()

    import wandb

    run = wandb.Api().sweep(args.sweep).best_run()  # best in the metric of the sweep
    save_config(args.model, run.config, "/".join(run.path), args.output)
    print(f"Saved the settings of run {run.name} to {args.output}")


if __name__ == "__main__":
    main()
