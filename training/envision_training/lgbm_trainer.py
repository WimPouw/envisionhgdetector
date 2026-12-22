"""Training LightGBM."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from envisionhgdetector.config_schema import LGBMConfig
from envisionhgdetector.features.registry import get_feature_set
from envisionhgdetector.models.lightgbm.model_file import save_model
from envisionhgdetector.state import Labels, ModelNames

from .data import Clips
from .trainer import Log, Trainer, concatenate_inside, select_windows


def _compute_class_weights(
    labels: np.ndarray,
    power: float,
) -> Dict[int, float]:
    """Compute class weights using inverse frequency with power scaling."""
    classes, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    weights = {}
    for cls, count in zip(classes, counts):
        weights[int(cls)] = (total / (len(classes) * count)) ** power
    return weights


class LGBMTrainer(Trainer):
    """Trains LightGBM on the features of all windows."""

    model_name = ModelNames.LIGHTGBM

    def __init__(self, config: LGBMConfig):
        super().__init__(config)
        self.feature_set = get_feature_set(config.features.set)
        if not self.feature_set.per_window:
            raise ValueError(f"Feature set {self.feature_set.name!r} has one row per frame; LightGBM needs one row per window.")
        # Turns the labels into the numbers of the model's output, in alphabetical order: 0 = Gesture, 1 = NoGesture
        self.label_encoder = LabelEncoder().fit(list(config.data.class_labels))
        self.scaler = StandardScaler()
        self.model: Optional[lgb.Booster] = None

    def deciding_frame(self) -> int:
        """The last frame, as at inference, which gives the result of a window to its last frame."""
        return self.config.features.window_length - 1

    def _extract_features(self, clips: Clips) -> Tuple[np.ndarray, np.ndarray, List[Optional[np.ndarray]]]:
        """Return the features of every window, the label of its clip as a number, and Trainer.windows_inside."""
        stride = self.config.training.window_stride
        features, labels = [], []
        for label, label_videos in clips.frames.items():
            for video in label_videos:
                features.append(self.feature_set.extract(video, self.config.features.window_length, stride))
                labels.extend([label] * len(features[-1]))
        inside = [clip for label in clips.frames for clip in self.windows_inside(clips.annotated[label], stride)]
        return np.concatenate(features), self.label_encoder.transform(labels), inside

    def _chosen_features(self, clips: Clips, what: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return the features and labels of the windows that config.data.windows chooses."""
        features, y, inside = self._extract_features(clips)
        chosen = select_windows(inside, self.config.data.windows, what)
        return (features, y) if chosen is None else (features[chosen], y[chosen])

    def fit(self, clips: Clips, val_clips: Optional[Clips], seed: int, log: Log) -> None:
        """Train the model. LightGBM uses all chosen windows, so the corpora and seed have no effect."""
        features, y = self._chosen_features(clips, "Training")
        features = self.scaler.fit_transform(features)
        class_weights = _compute_class_weights(y, self.config.model.class_weight_power)
        train_data = lgb.Dataset(features, label=y, weight=np.array([class_weights[label] for label in y]))

        valid_sets, valid_names = [train_data], ["train"]
        callbacks = [lgb.log_evaluation(period=50)]
        if val_clips is None:
            callbacks.append(lambda env: log({
                "iteration": env.iteration,
                **{f"train/{metric}": value for _, metric, value, _ in env.evaluation_result_list},
            }))
        else:
            val_features, val_y = self._chosen_features(val_clips, "Early stopping")
            valid_sets.append(lgb.Dataset(self.scaler.transform(val_features), label=val_y, reference=train_data))
            valid_names.append("val")
            if self.config.training.early_stopping_rounds is not None:
                callbacks.append(lgb.early_stopping(self.config.training.early_stopping_rounds))

        self.model = lgb.train(
            self.config.model.to_lgb_params(num_classes=len(self.label_encoder.classes_)),
            train_data,
            num_boost_round=self.config.model.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

    def predict(self, clips: Clips) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        features, y, inside = self._extract_features(clips)
        gesture = list(self.label_encoder.classes_).index(Labels.GESTURE)
        return y == gesture, self.model.predict(self.scaler.transform(features))[:, gesture], concatenate_inside(inside)

    def info(self) -> Dict[str, int]:
        return {"n_trees": self.model.num_trees()}

    def save(self, folder: Path) -> None:
        save_model(
            folder / "best_lightgbm.json",
            self.model,
            self.scaler,
            self.label_encoder.classes_,
            self.feature_set,
            self.config.features.window_length,
            self.config.features.target_fps,
        )
        pd.DataFrame({
            "feature": self.feature_set.feature_names,
            "importance": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False).to_csv(folder / "feature_importance.csv", index=False)
