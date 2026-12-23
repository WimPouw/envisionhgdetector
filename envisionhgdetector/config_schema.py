"""Configuration for training and inference.

A config file (YAML) has the sections data, features, model, training and validation. Two
sections are optional: sweep (the W&B search space) and provenance (where the file
comes from: machine, versions, run). Training and inference read it with the same
classes. The files are the only place for values: fields have no defaults here, so
a missing or misspelled name raises an error. The one exception are fields added later, see
ADDED_LATER: a file without one, such as the config a run saved before, still loads, with a warning.
"""

import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from .features.registry import get_feature_set
from .features.windowing import check_target_fps


# ============================================================================
# READING AND WRITING CONFIG FILES
# ============================================================================

def _check_names(where: str, names, required: set, optional: set = frozenset()) -> None:
    """Raise an error that lists the missing and unknown names."""
    missing = sorted(required - set(names))
    unknown = sorted(set(names) - required - optional, key=str)
    if missing or unknown:
        raise ValueError(f"{where}: missing {missing}, unknown {unknown}.")


# Fields added after configs were already saved, per section class, with the value that older files mean:
# what training did before the field existed
ADDED_LATER = {
    "DataConfig": {
        "windows": "all",  # 2026-12-22
        "exclude_corpora": [],  # 2026-12-23
    },
}


def _build_section(section_class: type, values: Any, where: str):
    """Turn one section of the file, e.g. "model", into its class, e.g. CNNModelConfig.

    Raises an error if a field is missing or unknown, e.g. "dropout" instead of
    "dropout_rate". A missing field of ADDED_LATER gets its value there, with a warning.
    Lists become tuples, other values are kept as they are. Only the names are checked,
    not whether a value makes sense.
    """
    if not isinstance(values, dict):
        raise ValueError(f"{where}: expected fields with values, found {values!r}.")
    for name, value in ADDED_LATER.get(section_class.__name__, {}).items():
        if name not in values:
            warnings.warn(f"{where}: no '{name}', the file is older than this field. Using {value!r}, "
                          "as training did before.")
            values = {**values, name: value}
    _check_names(where, values, required={field.name for field in fields(section_class)})
    return section_class(**{
        key: tuple(value) if isinstance(value, list) else value
        for key, value in values.items()
    })


class _ConfigFile:
    """Reading, writing and sweep values, shared by CNNConfig and LGBMConfig."""

    SECTIONS = ("data", "features", "model", "training", "validation")
    OPTIONAL_SECTIONS = ("sweep", "provenance")

    @classmethod
    def from_yaml(cls, path: str | Path):
        """Load a config file."""
        path = Path(path)
        with path.open() as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {path} has no sections.")
        _check_names(
            f"Sections in config file {path}", raw,
            required=set(cls.SECTIONS), optional=set(cls.OPTIONAL_SECTIONS),
        )

        section_classes = {field.name: field.type for field in fields(cls)}
        sections = {
            name: _build_section(
                section_classes[name], raw[name], f"Section '{name}' in config file {path}"
            )
            for name in cls.SECTIONS
        }
        return cls(**sections, **{name: raw.get(name) for name in cls.OPTIONAL_SECTIONS})

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        """Return the settings per section, e.g. {"model": {"dense_units": 128}}.

        Use it for W&B as well: W&B accepts nested configs.
        """
        return {
            name: {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(getattr(self, name)).items()
            }
            for name in self.SECTIONS
        }

    def to_yaml(self, path: str | Path) -> None:
        """Write a config file that from_yaml can load again."""
        content: Dict[str, Any] = self.to_dict()
        for name in self.OPTIONAL_SECTIONS:
            if getattr(self, name) is not None:
                content[name] = getattr(self, name)
        with Path(path).open("w") as f:
            yaml.safe_dump(content, f, sort_keys=False)

    def apply_sweep_values(self, values: Dict[str, Dict[str, Any]]) -> None:
        """Replace settings by the values of a W&B sweep run, given per section."""
        _check_names("Sections in the sweep", values, required=set(), optional=set(self.SECTIONS))
        for name, section_values in values.items():
            section = getattr(self, name)
            updated = {**asdict(section), **section_values}
            setattr(self, name, _build_section(type(section), updated, f"Section '{name}' in the sweep"))


WINDOW_CHOICES = ("all", "annotated")  # see DataConfig.windows


@dataclass
class DataConfig:
    """The training data."""

    npz_path: str
    class_labels: Tuple[str, ...]
    min_video_length: int  # shorter clips are left out; in frames, after skipping frames for target_fps
    # Training windows: all windows of a clip, or only those whose deciding frame (LightGBM: the last,
    # CNN: the middle) is inside the annotated time, without the padding. annotated needs a dataset
    # made with build_dataset.py --clips-info
    windows: str
    # Corpora left out of the training part, e.g. (SAGA,). Validation and test clips stay the same, so runs
    # with different values can be compared. Training only: final mode leaves them out of all clips
    exclude_corpora: Tuple[str, ...]

    def __post_init__(self):
        if self.windows not in WINDOW_CHOICES:
            raise ValueError(f"windows must be one of {WINDOW_CHOICES}, got {self.windows!r}.")
        if not isinstance(self.exclude_corpora, tuple) or not all(isinstance(c, str) for c in self.exclude_corpora):
            raise ValueError(f"exclude_corpora must be a list of corpus names, got {self.exclude_corpora!r}.")


@dataclass
class FeaturesConfig:
    """What the model receives as input. Training and inference both use these values."""

    set: str  # name of a feature set in features/registry.py; it also decides the number of features
    window_length: int  # frames per window
    target_fps: Optional[float]  # frames per second the model sees, see get_frame_step; null: every frame

    def __post_init__(self):
        get_feature_set(self.set)  # raises an error if it is unknown or cannot be used
        if not isinstance(self.window_length, int) or self.window_length < 1:
            raise ValueError(f"window_length must be a positive whole number, got {self.window_length!r}.")
        check_target_fps(self.target_fps)


@dataclass
class ValidationConfig:
    """Settings of cross-validation and holdout. No speaker is in both training and validation."""

    n_folds: int
    test_ratio: float  # holdout: part of the clips used for testing
    early_stopping_ratio: float  # holdout: part of the other clips that decide when to stop early
    eval_threshold: float  # gesture probability from which a window counts as Gesture in the metrics

    def __post_init__(self):
        for name in ("test_ratio", "early_stopping_ratio"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)!r}.")
        if not 0 <= self.eval_threshold <= 1:
            raise ValueError(f"eval_threshold must be between 0 and 1, got {self.eval_threshold!r}.")


# ============================================================================
# CNN
# ============================================================================

@dataclass
class CNNModelConfig:
    """Architecture of the CNN."""

    conv_filters: Tuple[int, ...]
    conv_kernel_size: int
    pool_size: int
    dense_units: int
    dropout_rate: float
    spatial_dropout_rate: float
    l2_weight: float
    preprocessing: str  # "basic" or "enhanced", see the layers in models/cnn/cnn_utils.py
    noise_stddev: float

    def __post_init__(self):
        if self.preprocessing not in ("basic", "enhanced"):
            raise ValueError(f"preprocessing must be 'basic' or 'enhanced', got {self.preprocessing!r}.")


@dataclass
class CNNTrainingConfig:
    """Training settings of the CNN. The optimizer is always Adam."""

    val_stride: int  # step between validation windows; training windows start at random frames
    learning_rate: float
    clipnorm: float
    batch_size: int
    steps_per_epoch: int
    epochs: int
    early_stopping_patience: Optional[int]
    label_smoothing: float
    seed: int


@dataclass
class CNNConfig(_ConfigFile):
    """Complete CNN config file."""

    data: DataConfig
    features: FeaturesConfig
    model: CNNModelConfig
    training: CNNTrainingConfig
    validation: ValidationConfig
    sweep: Optional[Dict[str, Any]] = None
    provenance: Optional[Dict[str, Any]] = None


# ============================================================================
# LIGHTGBM
# ============================================================================

@dataclass
class LGBMModelConfig:
    """LightGBM parameters."""

    num_leaves: int
    max_depth: int
    learning_rate: float
    n_estimators: int
    min_data_in_leaf: int
    feature_fraction: float
    bagging_fraction: float
    bagging_freq: int
    lambda_l1: float
    lambda_l2: float
    class_weight_power: float
    objective: str
    boosting_type: str
    metric: str

    def to_lgb_params(self, num_classes: int) -> Dict[str, Any]:
        """Return the parameters in the form lgb.train expects."""
        return {
            "objective": self.objective,
            "num_class": num_classes,
            "metric": self.metric,
            "boosting_type": self.boosting_type,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "verbose": -1,
            "num_threads": -1,
            "force_col_wise": True,
        }


@dataclass
class LGBMTrainingConfig:
    """Training settings of LightGBM."""

    window_stride: int  # step between training windows; inference uses every window
    early_stopping_rounds: Optional[int]
    seed: int


@dataclass
class LGBMConfig(_ConfigFile):
    """Complete LightGBM config file."""

    data: DataConfig
    features: FeaturesConfig
    model: LGBMModelConfig
    training: LGBMTrainingConfig
    validation: ValidationConfig
    sweep: Optional[Dict[str, Any]] = None
    provenance: Optional[Dict[str, Any]] = None


# ============================================================================
# INFERENCE
# ============================================================================

def default_if_none(value: Optional[float], default: float = 0.5) -> float:
    """Return default only when value is None, so an explicit 0.0 is kept."""
    return default if value is None else value


class Thresholds:
    """Thresholds of one model, chosen by the user at inference. They are not part of the config file.

    Args:
        gesture_threshold: A window counts as Gesture if its gesture probability is at or above this value.
        min_gap_s: Gestures with a gap of at most this many seconds are joined.
        min_length_s: Gestures shorter than this many seconds are dropped.
        mediapipe_min_detection_confidence: see HolisticProcessor
        mediapipe_min_tracking_confidence: see HolisticProcessor

    The arguments must be given by name.
    """

    def __init__(self,
        *,
        gesture_threshold: Optional[float] = None,
        min_gap_s: Optional[float] = None,
        min_length_s: Optional[float] = None,
        mediapipe_min_detection_confidence: Optional[float] = None,
        mediapipe_min_tracking_confidence: Optional[float] = None
    ):
        self.gesture_threshold = default_if_none(gesture_threshold)
        self.min_gap_s = default_if_none(min_gap_s, 0.3)
        self.min_length_s = default_if_none(min_length_s)

        self.mediapipe_min_detection_confidence = default_if_none(mediapipe_min_detection_confidence)
        self.mediapipe_min_tracking_confidence = default_if_none(mediapipe_min_tracking_confidence)


class CNN_B_Config:
    """What the CNN needs at inference: config file values, weights and thresholds."""

    def __init__(self, config: CNNConfig, weights_path: Path, thresholds: Thresholds):
        self.weights_path = weights_path
        self.thresholds = thresholds

        self.feature_set = get_feature_set(config.features.set)
        self.window_length = config.features.window_length
        self.target_fps = config.features.target_fps
        if self.feature_set.per_window:
            raise ValueError(
                f"Feature set {self.feature_set.name!r} has one row per window; the CNN needs one row per frame."
            )

        self.model = config.model


class LIGHTGBM_Config:
    """What LightGBM needs at inference: config file values, weights and thresholds."""

    def __init__(self, config: LGBMConfig, weights_path: Path, thresholds: Thresholds):
        self.weights_path = weights_path
        self.thresholds = thresholds

        self.feature_set = get_feature_set(config.features.set)
        self.window_length = config.features.window_length
        self.target_fps = config.features.target_fps
        if not self.feature_set.per_window:
            raise ValueError(
                f"Feature set {self.feature_set.name!r} has one row per frame; LightGBM needs one row per window."
            )
        self.gesture_labels = config.data.class_labels

        self.min_detection_confidence = thresholds.mediapipe_min_detection_confidence
        self.min_tracking_confidence = thresholds.mediapipe_min_tracking_confidence
