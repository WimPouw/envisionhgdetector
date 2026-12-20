"""Cross-validation, holdout and final training. They work the same for all models, see Trainer."""

import json
import time
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np

from envisionhgdetector.config_schema import CNNConfig, LGBMConfig
from envisionhgdetector.default_config import DEFAULT_CONFIGS
from envisionhgdetector.state import Labels

from .data import (
    create_holdout_split,
    create_speaker_folds,
    extract_all_videos,
    extract_videos_for_speakers,
    get_speaker_video_map,
    load_structured_dataset,
    print_dataset_summary,
)
from .evaluation import evaluate_windows
from .reproducibility import get_environment_info, set_seeds

Config = CNNConfig | LGBMConfig
Videos = Dict[str, List[np.ndarray]]  # landmark frames of every clip, per label
Log = Callable[[Dict[str, Any]], None]  # receives values during training, e.g. {"train/loss": 0.5}


class Trainer(ABC):
    """Trains one model. Every fold uses a new trainer."""

    model_name: str  # see ModelNames

    def __init__(self, config: Config):
        self.config = config

    @abstractmethod
    def fit(self, videos: Videos, corpora: Dict[str, List[str]], val_videos: Optional[Videos], seed: int, log: Log) -> None:
        """Train the model. corpora has the corpus of every clip in videos.

        val_videos decide when to stop early. Without them, the model is trained to the end.
        """

    @abstractmethod
    def predict(self, videos: Videos) -> Tuple[np.ndarray, np.ndarray]:
        """Return for every window if its clip is a gesture, and the gesture probability of the model."""

    @abstractmethod
    def info(self) -> Dict[str, int]:
        """Return facts about the training, e.g. the number of epochs."""

    @abstractmethod
    def save(self, folder: Path) -> None:
        """Save the model in the format that inference loads."""


# ============================================================================
# SHARED STEPS
# ============================================================================

def _load_dataset(config: Config) -> Dict[str, Any]:
    """Load the clips and print how many are too short."""
    if set(config.data.class_labels) != {Labels.GESTURE, Labels.NOGESTURE}:
        raise ValueError(f"The models need the labels Gesture and NoGesture, got {config.data.class_labels}.")
    if config.data.min_video_length < config.features.window_length:
        raise ValueError(
            f"min_video_length ({config.data.min_video_length}) must be at least window_length "
            f"({config.features.window_length}), because a shorter clip has no window."
        )
    dataset = load_structured_dataset(config.data, config.features.target_fps)
    for label in config.data.class_labels:
        clips = dataset[f"{label}_landmarks"]
        n_short = sum(len(clip) < config.data.min_video_length for clip in clips)
        print(f"{label}: {n_short} of {len(clips)} clips left out, shorter than {config.data.min_video_length} frames")
    return dataset


def _get_log(use_wandb: bool) -> Log:
    """Return the function that sends values to W&B, or one that does nothing."""
    if not use_wandb:
        return lambda values: None
    import wandb
    return wandb.log


def _save(trainer: Trainer, folder: Path, results: Dict[str, Any]) -> None:
    """Save the model, its config file and the results. GestureDetector can load the two files."""
    folder.mkdir(parents=True, exist_ok=True)
    trainer.save(folder)
    config = replace(trainer.config, provenance={**get_environment_info(), **trainer.info()})
    config.to_yaml(folder / DEFAULT_CONFIGS[trainer.model_name])
    _save_results(folder, results)


def _save_results(folder: Path, results: Dict[str, Any]) -> None:
    (folder / "results.json").write_text(json.dumps(results, indent=2))


# ============================================================================
# TRAINING MODES
# ============================================================================

def train_cv(trainer_class: Type[Trainer], config: Config, output_dir: Path, use_wandb: bool) -> Dict[str, float]:
    """Cross-validation: train once per fold and return the mean and standard deviation of the metrics."""
    log = _get_log(use_wandb)
    set_seeds(config.training.seed)
    dataset = _load_dataset(config)
    labels, min_length = config.data.class_labels, config.data.min_video_length
    folds = create_speaker_folds(get_speaker_video_map(dataset, labels, min_length), config.validation.n_folds)

    all_results = []
    for fold_idx, (train_speakers, val_speakers) in enumerate(folds):
        videos, corpora = extract_videos_for_speakers(dataset, train_speakers, labels, min_length)
        val_videos, _ = extract_videos_for_speakers(dataset, val_speakers, labels, min_length)
        print_dataset_summary(videos, f"FOLD {fold_idx + 1} — TRAIN")
        print_dataset_summary(val_videos, f"FOLD {fold_idx + 1} — VAL")

        trainer = trainer_class(config)
        trainer.fit(
            videos, corpora, val_videos, seed=config.training.seed + fold_idx,
            log=lambda values, fold=fold_idx: log({**values, "fold": fold}),
        )
        metrics = evaluate_windows(*trainer.predict(val_videos), config.validation.eval_threshold)
        results = {**metrics, **trainer.info()}
        log({**{f"val/{key}": value for key, value in results.items()}, "fold": fold_idx})
        _save(trainer, output_dir / f"fold_{fold_idx + 1}", results)
        all_results.append(results)

    summary = {}
    for key in all_results[0]:
        values = [results[key] for results in all_results]
        summary[f"mean_{key}"] = float(np.mean(values))
        summary[f"std_{key}"] = float(np.std(values))
    log(summary)
    _save_results(output_dir, summary)
    return summary


def train_holdout(
    trainer_class: Type[Trainer], config: Config, output_dir: Path, test_ratio: float, inner_val_ratio: float, use_wandb: bool
) -> Dict[str, Any]:
    """Train on part of the speakers and test on the others.

    inner_val_ratio of the training videos decide when to stop early, so the test speakers have
    no influence on the training.
    """
    log = _get_log(use_wandb)
    set_seeds(config.training.seed)
    dataset = _load_dataset(config)
    labels, min_length = config.data.class_labels, config.data.min_video_length
    speaker_map = get_speaker_video_map(dataset, labels, min_length)
    train_speakers, test_speakers = create_holdout_split(speaker_map, test_ratio)
    fit_speakers, val_speakers = create_holdout_split(
        {speaker: speaker_map[speaker] for speaker in train_speakers}, inner_val_ratio
    )

    videos, corpora = extract_videos_for_speakers(dataset, fit_speakers, labels, min_length)
    val_videos, _ = extract_videos_for_speakers(dataset, val_speakers, labels, min_length)
    test_videos, _ = extract_videos_for_speakers(dataset, test_speakers, labels, min_length)
    print_dataset_summary(videos, "HOLDOUT — TRAIN")
    print_dataset_summary(val_videos, "HOLDOUT — EARLY STOPPING")
    print_dataset_summary(test_videos, "HOLDOUT — TEST")

    trainer = trainer_class(config)
    trainer.fit(videos, corpora, val_videos, seed=config.training.seed, log=log)
    results = {
        **evaluate_windows(*trainer.predict(test_videos), config.validation.eval_threshold),
        **trainer.info(),
        "n_train_speakers": len(train_speakers),
        "n_test_speakers": len(test_speakers),
    }
    log({f"test/{key}": value for key, value in results.items()})
    _save(trainer, output_dir, results)
    return results


def train_final(trainer_class: Type[Trainer], config: Config, output_dir: Path, use_wandb: bool) -> None:
    """Train on all clips, without validation and early stopping. This is the model to use for inference."""
    set_seeds(config.training.seed)
    dataset = _load_dataset(config)
    videos, corpora = extract_all_videos(dataset, config.data.class_labels, config.data.min_video_length)
    print_dataset_summary(videos, "FINAL TRAINING — ALL DATA")

    trainer = trainer_class(config)
    start_time = time.time()
    trainer.fit(videos, corpora, None, seed=config.training.seed, log=_get_log(use_wandb))
    _save(trainer, output_dir, {**trainer.info(), "training_time_seconds": time.time() - start_time})

    if use_wandb:
        import wandb
        artifact = wandb.Artifact(f"best-{trainer.model_name}-model", type="model")
        artifact.add_dir(str(output_dir))
        wandb.log_artifact(artifact)
    print(f"Model saved to {output_dir}")
