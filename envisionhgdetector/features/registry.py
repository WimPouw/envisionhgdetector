"""All feature sets by name. Models select a feature set here, for training and inference."""

from dataclasses import dataclass
from typing import Callable, List, Optional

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


@dataclass(frozen=True)
class FeatureSet:
    """One feature set.

    per_window is False for functions called as extract(results, width, height), which return
    the values of one frame, and True for extract(video, window_length, stride), which returns
    one row per window. A feature set with a known problem cannot be selected.

    Raise version whenever the values of a feature set change. Models store it, so a model
    trained on other values is not used by accident.
    """

    name: str
    extract: Callable
    feature_names: List[str]
    per_window: bool
    version: int
    problem: Optional[str] = None

    @property
    def width(self) -> int:
        """Number of values per frame or per window."""
        return len(self.feature_names)


FEATURE_SETS = {
    feature_set.name: feature_set
    for feature_set in (
        FeatureSet("world", extract_world, WORLD_FEATURE_NAMES, per_window=False, version=1),
        FeatureSet("basic", extract_basic, BASIC_FEATURE_NAMES, per_window=False, version=1, problem=BASIC_EXTENDED_PROBLEM),
        FeatureSet("extended", extract_extended, EXTENDED_FEATURE_NAMES, per_window=False, version=1, problem=BASIC_EXTENDED_PROBLEM),
        FeatureSet("engineered", extract_engineered, ENGINEERED_FEATURE_NAMES, per_window=True, version=1),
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
