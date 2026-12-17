"""Saving and loading trained LightGBM models.

A model is saved as one JSON file. It holds the trees in LightGBM's own text format, the
scaler values, the class labels and the features the model was trained with.

Models used to be saved as a pickle (.pkl, with joblib). We changed this because a pickle can
stop working after an upgrade of numpy or scikit-learn, and opening one can run hidden code.
Old .pkl files can still be loaded, but only open files from people you trust. They do not
say which features they need.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler

from ...features.registry import FeatureSet
from ...features.windowing import check_target_fps


@dataclass
class SavedModel:
    """Content of a model file. The last four values are None if the file does not state them."""

    model: lgb.Booster
    scaler: StandardScaler
    class_labels: Tuple[str, ...]  # in the order of the model's output
    feature_set: Optional[str]
    feature_version: Optional[int]
    window_length: Optional[int]  # if None, the value in the config is used, with a warning
    target_fps: Optional[float]  # None: every frame, or not stated (old files)


def save_model(
    path: str | Path,
    model: lgb.Booster,
    scaler: StandardScaler,
    class_labels: Sequence[str],
    feature_set: FeatureSet,
    window_length: int,
    target_fps: Optional[float],
) -> None:
    """Save a trained model.

    class_labels must be in the order of the model's output: pass label_encoder.classes_, not
    the labels from the config. A wrong order cannot be detected and swaps the predictions.
    """
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError(f"A LightGBM model is saved as a .json file, got {path.name!r}.")
    if not model.num_feature() == scaler.n_features_in_ == feature_set.width:
        raise ValueError(
            f"The number of features differs: model {model.num_feature()}, scaler {scaler.n_features_in_}, "
            f"feature set {feature_set.name!r} {feature_set.width}."
        )
    if model.num_model_per_iteration() != len(class_labels):
        raise ValueError(f"The model has {model.num_model_per_iteration()} outputs, but there are {len(class_labels)} labels.")
    if not isinstance(window_length, int) or window_length < 1:
        raise ValueError(f"window_length must be a positive whole number, got {window_length!r}.")
    check_target_fps(target_fps)
    if scaler.mean_ is None or scaler.scale_ is None:
        raise ValueError("The scaler must use both the mean and the standard deviation.")

    content = {
        "class_labels": [str(label) for label in class_labels],
        "features": {
            "set": feature_set.name,
            "version": feature_set.version,
            "window_length": window_length,
            "target_fps": target_fps,
        },
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "model": model.model_to_string(),
    }
    text = json.dumps(content, indent=1, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def load_model(path: str | Path) -> SavedModel:
    """Load a model saved by save_model, or an older .pkl file."""
    path = Path(path)
    if path.suffix == ".json":
        return _from_json(json.loads(path.read_text(encoding="utf-8")))
    if path.suffix == ".pkl":
        return _from_pickle(joblib.load(path))
    raise ValueError(f"unknown file type {path.suffix!r}, use .json or .pkl.")


def _from_json(content: Dict[str, Any]) -> SavedModel:
    try:
        features = content["features"]
        scaler = StandardScaler()
        scaler.mean_ = np.array(content["scaler"]["mean"], dtype=np.float64)
        scaler.scale_ = np.array(content["scaler"]["scale"], dtype=np.float64)
        scaler.n_features_in_ = len(scaler.mean_)
        return SavedModel(
            model=lgb.Booster(model_str=content["model"]),
            scaler=scaler,
            class_labels=tuple(content["class_labels"]),
            feature_set=features["set"],
            feature_version=features["version"],
            window_length=features["window_length"],
            target_fps=features["target_fps"],
        )
    except KeyError as e:
        raise ValueError(f"the model file has no {e}.") from e


def _from_pickle(content: Dict[str, Any]) -> SavedModel:
    if not isinstance(content["model"], lgb.Booster):
        raise ValueError(f"the file holds a {type(content['model']).__name__}, expected a LightGBM Booster.")
    return SavedModel(
        model=content["model"],
        scaler=content["scaler"],
        # The label encoder turned the labels into the numbers the model was trained on, so its
        # order is the order of the model's output. It is alphabetical: 0 = Gesture, 1 = NoGesture.
        class_labels=tuple(str(label) for label in content["label_encoder"].classes_),
        feature_set=None,
        feature_version=None,
        window_length=content.get("window_size"),
        target_fps=None,
    )
