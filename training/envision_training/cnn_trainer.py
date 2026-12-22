"""Training the CNN."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from envisionhgdetector.config_schema import CNNConfig
from envisionhgdetector.default_config import DEFAULT_WEIGHTS
from envisionhgdetector.features.registry import get_feature_set
from envisionhgdetector.features.windowing import create_windows
from envisionhgdetector.models.cnn.cnn_utils import build_cnn
from envisionhgdetector.state import Labels, ModelNames

from .data import Clips
from .reproducibility import setup_gpu
from .trainer import Log, Trainer, concatenate_inside, select_windows


def make_train_generator(
    videos: Dict[str, List[np.ndarray]],
    corpora: Dict[str, List[str]],
    starts: Dict[str, List[np.ndarray]],
    batch_size: int,
    window_length: int,
    seed: int,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield batches of random windows: first a random corpus, then a label, a clip and a start frame.

    So every corpus and label is used equally often, however many clips it has. starts has the
    frames a window of each clip may start at; clips without any are left out. Corpora with only
    one label are left out.
    """
    rng = np.random.default_rng(seed)

    clips: Dict[str, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))  # corpus → label → clips
    for label, label_videos in videos.items():
        for video, corpus, clip_starts in zip(label_videos, corpora[label], starts[label], strict=True):
            if len(clip_starts):
                clips[corpus][label].append((video, clip_starts))
    used_corpora = [corpus for corpus in clips if len(clips[corpus]) >= 2]
    if not used_corpora:
        raise ValueError("No corpora with 2+ classes found")

    while True:
        batch, is_gesture = [], []
        for _ in range(batch_size):
            corpus = rng.choice(used_corpora)
            label = rng.choice(list(clips[corpus]))
            video, clip_starts = clips[corpus][label][rng.integers(len(clips[corpus][label]))]
            start = clip_starts[rng.integers(len(clip_starts))]
            batch.append(video[start : start + window_length])
            is_gesture.append([label == Labels.GESTURE])
        yield np.array(batch, dtype=np.float32), np.array(is_gesture, dtype=np.float32)


class CNNTrainer(Trainer):
    """Trains the CNN on random windows, see make_train_generator."""

    model_name = ModelNames.CNN_B

    def __init__(self, config: CNNConfig):
        super().__init__(config)
        setup_gpu()
        self.feature_set = get_feature_set(config.features.set)
        if self.feature_set.from_world is None:
            raise ValueError(f"Feature set {self.feature_set.name!r} cannot be made from the world landmarks in the training data.")
        self.model = build_cnn(config.features.window_length, self.feature_set.width, config.model)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=config.training.learning_rate, clipnorm=config.training.clipnorm
            ),
            loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=config.training.label_smoothing),
        )
        self.history = pd.DataFrame()  # one row per epoch

    def deciding_frame(self) -> int:
        """The middle frame, so a short gesture is in the middle of the window and the padding at its edges."""
        return self.config.features.window_length // 2

    def _train_starts(self, clips: Clips) -> Dict[str, List[np.ndarray]]:
        """Return the frames a training window of every clip may start at, see config.data.windows."""
        window_length = self.config.features.window_length
        starts = {}
        for label, label_videos in clips.frames.items():
            all_starts = [np.arange(len(video) - window_length + 1) for video in label_videos]
            inside = self.windows_inside(clips.annotated[label], stride=1)
            chosen = select_windows(inside, self.config.data.windows, f"Training {label}")
            if chosen is None:
                starts[label] = all_starts
            else:
                starts[label] = [clip_starts[clip_inside] for clip_starts, clip_inside in zip(all_starts, inside, strict=True)]
        return starts

    def fit(self, clips: Clips, val_clips: Optional[Clips], seed: int, log: Log) -> None:
        training = self.config.training
        starts = self._train_starts(clips)
        videos = {label: [self.feature_set.from_world(video) for video in label_videos] for label, label_videos in clips.frames.items()}
        callbacks = [tf.keras.callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs: log({
                "epoch": epoch, **{key: logs[name] for key, name in (("train/loss", "loss"), ("val/loss", "val_loss")) if name in logs}
            })
        )]
        validation_data = None
        if val_clips is not None:
            is_gesture, windows, inside = self._make_windows(val_clips)
            chosen = select_windows(inside, self.config.data.windows, "Early stopping")
            if chosen is not None:
                is_gesture, windows = is_gesture[chosen], windows[chosen]
            validation_data = (windows, is_gesture.astype(np.float32).reshape(-1, 1))
            if training.early_stopping_patience is not None:
                callbacks.append(tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=training.early_stopping_patience, restore_best_weights=True
                ))

        history = self.model.fit(
            make_train_generator(videos, clips.corpora, starts, training.batch_size, self.config.features.window_length, seed),
            steps_per_epoch=training.steps_per_epoch,
            epochs=training.epochs,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )
        self.history = pd.DataFrame(history.history)

    def _make_windows(self, clips: Clips) -> Tuple[np.ndarray, np.ndarray, List[Optional[np.ndarray]]]:
        """Cut every clip into windows, for validation. Return if they are gestures, the windows, and Trainer.windows_inside."""
        is_gesture, windows = [], []
        for label, label_videos in clips.frames.items():
            for video in label_videos:
                video_windows = create_windows(
                    self.feature_set.from_world(video), self.config.features.window_length, self.config.training.val_stride
                )
                windows.append(video_windows)
                is_gesture.append(np.full(len(video_windows), label == Labels.GESTURE))
        inside = [clip for label in clips.frames for clip in self.windows_inside(clips.annotated[label], self.config.training.val_stride)]
        return np.concatenate(is_gesture), np.concatenate(windows), inside

    def predict(self, clips: Clips) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        is_gesture, windows, inside = self._make_windows(clips)
        return is_gesture, self.model.predict(windows, batch_size=256, verbose=0)[:, 0], concatenate_inside(inside)

    def info(self) -> Dict[str, int]:
        return {"epochs_trained": len(self.history)}

    def save(self, folder: Path) -> None:
        self.model.save_weights(folder / DEFAULT_WEIGHTS[self.model_name])
        self.history.to_csv(folder / "training_history.csv", index=False)
