"""All feature sets by name. Models select a feature set here, for training and inference."""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .engineered import ENGINEERED_FEATURE_NAMES, extract_engineered
from .frame_features import (
    BASIC_EXTENDED_PROBLEM,
    BASIC_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    extract_basic,
    extract_extended,
    extract_world,
)
from .landmarks import WORLD_FEATURE_NAMES
from .no_visibility import (
    ENGINEERED_NO_VISIBILITY_NAMES,
    WORLD_NO_VISIBILITY_NAMES,
    WORLD_WINDOW_NO_VISIBILITY_NAMES,
    extract_engineered_no_visibility,
    extract_world_no_visibility,
    extract_world_window_no_visibility,
    remove_visibility,
)


@dataclass(frozen=True)
class FeatureSet:
    """One feature set.

    per_window is False for functions called as extract(results, width, height), which return
    the values of one frame, and True for extract(video, window_length, stride), which returns
    one row per window. A feature set with a known problem cannot be selected.
    from_world makes the values of a per-frame set from the 92 world values, shape (n_frames, 92).
    None if that is not possible: the set can then not be used for training or for landmarks.
    Note:
    Raise version whenever the values of a feature set change. Models store it, so a model
    trained on other values is not used by accident.
    """

    name: str
    extract: Callable
    feature_names: List[str]
    per_window: bool
    version: int
    problem: Optional[str] = None
    from_world: Optional[Callable] = None

    @property
    def width(self) -> int:
        """Number of values per frame or per window."""
        return len(self.feature_names)

    def extract_window(self, window: np.ndarray) -> np.ndarray:
        """Features of one window, for a feature set with per_window=True.

        There is no next window, so the stride passed on has no effect.
        """
        return self.extract(window, window_length=len(window), stride=1)[0]


FEATURE_SETS = {
    feature_set.name: feature_set
    for feature_set in (
        FeatureSet("world", extract_world, WORLD_FEATURE_NAMES, per_window=False, version=1, from_world=np.asarray),
        FeatureSet("basic", extract_basic, BASIC_FEATURE_NAMES, per_window=False, version=1, problem=BASIC_EXTENDED_PROBLEM),
        FeatureSet("extended", extract_extended, EXTENDED_FEATURE_NAMES, per_window=False, version=1, problem=BASIC_EXTENDED_PROBLEM),
        FeatureSet("engineered", extract_engineered, ENGINEERED_FEATURE_NAMES, per_window=True, version=1),
        # To test if the models need the visibility scores
        FeatureSet(
            "world_no_visibility", extract_world_no_visibility, WORLD_NO_VISIBILITY_NAMES,
            per_window=False, version=1, from_world=remove_visibility,
        ),
        FeatureSet(
            "engineered_no_visibility", extract_engineered_no_visibility, ENGINEERED_NO_VISIBILITY_NAMES,
            per_window=True, version=1,
        ),
        FeatureSet(
            "world_window_no_visibility", extract_world_window_no_visibility, WORLD_WINDOW_NO_VISIBILITY_NAMES,
            per_window=True, version=1,
        ),
    )
}


def get_feature_set(name: str) -> FeatureSet:
    """Return a feature set by name, or raise an error if it is unknown or has a known problem."""
    if name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {name!r}. Use one of {list(FEATURE_SETS)}.")
    feature_set = FEATURE_SETS[name]
    if feature_set.problem is not None:
        raise NotImplementedError(f"Feature set {name!r} cannot be used yet: {feature_set.problem}")
    return feature_set
