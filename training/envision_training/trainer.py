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
    CORPORA,
    Clips,
    create_holdout_split,
    create_speaker_folds,
    extract_all_videos,
    extract_videos_for_speakers,
    get_speaker_video_map,
    load_structured_dataset,
    print_dataset_summary,
    windows_inside,
)
from .evaluation import evaluate_windows
from .reproducibility import get_run_info, set_seeds

Config = CNNConfig | LGBMConfig
Log = Callable[[Dict[str, Any]], None]  # receives values during training, e.g. {"train/loss": 0.5}


class Trainer(ABC):
    """Trains one model. Every fold uses a new trainer."""

    model_name: str  # see ModelNames

    def __init__(self, config: Config):
        self.config = config

    @abstractmethod
    def fit(self, clips: Clips, val_clips: Optional[Clips], seed: int, log: Log) -> None:
        """Train the model on the windows that config.data.windows chooses.

        val_clips decide when to stop early, also with the windows that config.data.windows chooses.
        Without them, the model is trained to the end.
        """

    @abstractmethod
    def predict(self, clips: Clips) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return for all windows if its clip is a gesture, the gesture probability of the model, and
        if the window is inside the annotated time (None if a clip has no annotated time)."""

    @abstractmethod
    def deciding_frame(self) -> int:
        """Return the position in a window of the frame that the window's result is for."""

    def windows_inside(self, annotated: List[Optional[np.ndarray]], stride: int) -> List[Optional[np.ndarray]]:
        """Return for every clip which of its windows are inside the annotated time, see data.windows_inside."""
        return [
            None if clip is None else windows_inside(clip, self.config.features.window_length, stride, self.deciding_frame())
            for clip in annotated
        ]

    @abstractmethod
    def info(self) -> Dict[str, int]:
        """Return facts about the training, e.g. the number of epochs."""

    @abstractmethod
    def save(self, folder: Path) -> None:
        """Save the model in the format that inference loads."""


# ============================================================================
# SHARED STEPS
# ============================================================================

def select_windows(inside: List[Optional[np.ndarray]], windows: str, part: str) -> Optional[np.ndarray]:
    """Return which windows to use, as one value per window of all clips together, or None for all windows.

    inside is the result of Trainer.windows_inside. windows is config.data.windows. Prints how many are used,
    with part, the part of the data the clips are, e.g. "Fold 1 training".
    """
    if windows == "all":
        return None
    mask = np.concatenate(inside)
    n_without = sum(not clip.any() for clip in inside)
    print(f"{part}: {mask.sum()} of {len(mask)} windows inside the annotated time, "
          f"{n_without} of {len(inside)} clips have none")
    return mask


def concatenate_inside(inside: List[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    """Return the result of Trainer.windows_inside for all clips together, or None if a clip has no annotated time."""
    if any(clip is None for clip in inside):
        return None
    return np.concatenate(inside)


def _scores(trainer: Trainer, clips: Clips) -> Dict[str, Dict[str, Any]]:
    """Return the metrics on all windows and, if every clip has an annotated time, on the windows inside it."""
    threshold = trainer.config.validation.eval_threshold
    is_gesture, probabilities, inside = trainer.predict(clips)
    scores = {"all": evaluate_windows(is_gesture, probabilities, threshold)}
    if inside is not None and len(set(is_gesture[inside])) == 2:  # roc_auc needs both labels
        scores["annotated"] = evaluate_windows(is_gesture[inside], probabilities[inside], threshold)
    return scores


def _pick_clips(clips: Clips, keep: Callable[[str], bool]) -> Clips:
    """Return the clips whose corpus keep accepts."""
    kept = {label: [keep(name) for name in names] for label, names in clips.corpora.items()}

    def pick(values: Dict[str, list]) -> Dict[str, list]:
        return {label: [value for value, is_kept in zip(clip_values, kept[label]) if is_kept]
                for label, clip_values in values.items()}

    return Clips(pick(clips.frames), pick(clips.corpora), pick(clips.annotated))


def corpus_clips(clips: Clips, corpus: str) -> Clips:
    """Return the clips of one corpus."""
    return _pick_clips(clips, lambda name: name == corpus)


def exclude_corpora(clips: Clips, corpora: Tuple[str, ...], part: str) -> Clips:
    """Return the clips without those of corpora (config.data.exclude_corpora).

    Prints how many are left out, with part, the part of the data the clips are, e.g. "Fold 1 training".
    """
    if not corpora:
        return clips
    kept = _pick_clips(clips, lambda name: name not in corpora)
    n_clips, n_kept = (sum(len(frames) for frames in c.frames.values()) for c in (clips, kept))
    print(f"{part}: {n_clips - n_kept} of {n_clips} clips left out, those of {', '.join(corpora)}")
    for label, frames in kept.frames.items():
        if not frames:
            raise ValueError(f"{part}: no {label} clips are left without {', '.join(corpora)}.")
    return kept


def _evaluate(trainer: Trainer, clips: Clips) -> Dict[str, Any]:
    """Return the metrics on the windows that config.data.windows chooses, with the same names as before.

    Also returns them for all windows, as all_<metric>, and, if every clip has an annotated time, for the
    windows inside it, as annotated_<metric>. So runs with either choice can be compared on the same windows.
    The same for the clips of every corpus, as corpus_<corpus>_all_<metric> and corpus_<corpus>_annotated_<metric>,
    with their number as corpus_<corpus>_n_clips. A corpus whose clips have only one label is left out.
    """
    scores = _scores(trainer, clips)
    results = dict(scores[trainer.config.data.windows])
    for windows, metrics in scores.items():
        results.update({f"{windows}_{key}": value for key, value in metrics.items()})
    for corpus in sorted(set().union(*clips.corpora.values())):
        one_corpus = corpus_clips(clips, corpus)
        if not all(one_corpus.frames.values()):
            print(f"{corpus}: no score, its clips have only one label")
            continue
        results[f"corpus_{corpus}_n_clips"] = sum(len(frames) for frames in one_corpus.frames.values())
        for windows, metrics in _scores(trainer, one_corpus).items():
            results.update({f"corpus_{corpus}_{windows}_{key}": value for key, value in metrics.items()})
    return results


def _load_dataset(config: Config) -> Dict[str, Any]:
    """Load the clips and print how many are too short."""
    if set(config.data.class_labels) != {Labels.GESTURE, Labels.NOGESTURE}:
        raise ValueError(f"The models need the labels Gesture and NoGesture, got {config.data.class_labels}.")
    if config.data.min_video_length < config.features.window_length:
        raise ValueError(
            f"min_video_length ({config.data.min_video_length}) must be at least window_length "
            f"({config.features.window_length}), because a shorter clip has no window."
        )
    unknown = sorted(set(config.data.exclude_corpora) - set(CORPORA))
    if unknown:
        raise ValueError(f"exclude_corpora has unknown corpora {unknown}, expected some of {CORPORA}.")
    dataset = load_structured_dataset(config.data, config.features.target_fps)
    for label in config.data.class_labels:
        clips = dataset[f"{label}_landmarks"]
        n_short = sum(len(clip) < config.data.min_video_length for clip in clips)
        print(f"{label}: {n_short} of {len(clips)} clips left out, shorter than {config.data.min_video_length} frames")
        n_unknown = sum(annotated is None for annotated in dataset[f"{label}_annotated"])
        if config.data.windows == "annotated" and n_unknown:
            raise ValueError(
                f"windows is annotated, but {n_unknown} {label} clips have no annotated time. "
                "Make the dataset with build_dataset.py --clips-info."
            )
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
    config = replace(trainer.config, provenance={**get_run_info(trainer.config.data.npz_path), **trainer.info()})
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
        clips = extract_videos_for_speakers(dataset, train_speakers, labels, min_length)
        clips = exclude_corpora(clips, config.data.exclude_corpora, f"Fold {fold_idx + 1} training")
        val_clips = extract_videos_for_speakers(dataset, val_speakers, labels, min_length)
        print_dataset_summary(clips.frames, f"FOLD {fold_idx + 1} — TRAIN")
        print_dataset_summary(val_clips.frames, f"FOLD {fold_idx + 1} — VAL")

        trainer = trainer_class(config)
        trainer.fit(
            clips, val_clips, seed=config.training.seed + fold_idx,
            log=lambda values, fold=fold_idx: log({**values, "fold": fold}),
        )
        results = {**_evaluate(trainer, val_clips), **trainer.info()}
        log({**{f"val/{key}": value for key, value in results.items()}, "fold": fold_idx})
        _save(trainer, output_dir / f"fold_{fold_idx + 1}", results)
        all_results.append(results)

    # A corpus can be missing from the validation part of a fold: its metrics are the mean of the other folds
    summary = {}
    for key in dict.fromkeys(key for results in all_results for key in results):
        values = [results[key] for results in all_results if key in results]
        summary[f"mean_{key}"] = float(np.mean(values))
        summary[f"std_{key}"] = float(np.std(values))
        if key.startswith("corpus_") and key.endswith("_n_clips"):
            summary[key.removesuffix("n_clips") + "n_folds"] = len(values)
    log(summary)
    _save_results(output_dir, summary)
    return summary


def train_holdout(trainer_class: Type[Trainer], config: Config, output_dir: Path, use_wandb: bool) -> Dict[str, Any]:
    """Train on part of the speakers and test on the others.

    Some of the training speakers decide when to stop early, so the test speakers have no influence
    on the training.
    """
    log = _get_log(use_wandb)
    set_seeds(config.training.seed)
    dataset = _load_dataset(config)
    labels, min_length = config.data.class_labels, config.data.min_video_length
    speaker_map = get_speaker_video_map(dataset, labels, min_length)
    train_speakers, test_speakers = create_holdout_split(speaker_map, config.validation.test_ratio)
    fit_speakers, val_speakers = create_holdout_split(
        {speaker: speaker_map[speaker] for speaker in train_speakers}, config.validation.early_stopping_ratio
    )

    clips = extract_videos_for_speakers(dataset, fit_speakers, labels, min_length)
    clips = exclude_corpora(clips, config.data.exclude_corpora, "Holdout training")
    val_clips = extract_videos_for_speakers(dataset, val_speakers, labels, min_length)
    test_clips = extract_videos_for_speakers(dataset, test_speakers, labels, min_length)
    print_dataset_summary(clips.frames, "HOLDOUT — TRAIN")
    print_dataset_summary(val_clips.frames, "HOLDOUT — EARLY STOPPING")
    print_dataset_summary(test_clips.frames, "HOLDOUT — TEST")

    trainer = trainer_class(config)
    trainer.fit(clips, val_clips, seed=config.training.seed, log=log)
    results = {
        **_evaluate(trainer, test_clips),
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
    clips = extract_all_videos(dataset, config.data.class_labels, config.data.min_video_length)
    clips = exclude_corpora(clips, config.data.exclude_corpora, "Final training")
    print_dataset_summary(clips.frames, "FINAL TRAINING — ALL DATA")

    trainer = trainer_class(config)
    start_time = time.time()
    trainer.fit(clips, None, seed=config.training.seed, log=_get_log(use_wandb))
    _save(trainer, output_dir, {**trainer.info(), "training_time_seconds": time.time() - start_time})

    if use_wandb:
        import wandb
        artifact = wandb.Artifact(f"best-{trainer.model_name}-model", type="model")
        artifact.add_dir(str(output_dir))
        wandb.log_artifact(artifact)
    print(f"Model saved to {output_dir}")
