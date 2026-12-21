"""Kinematic features of a gesture, from made-up landmarks."""

import numpy as np
import pytest

from envisionhgdetector.analysis import gesture_kinematics

HOLD_FEATURES = ("hold_count", "hold_time", "hold_avg_duration")


def test_failed_holds_are_nan_and_not_zero(monkeypatch):
    landmarks = np.random.default_rng(0).normal(size=(30, 33, 3))
    normal = gesture_kinematics.compute_kinematic_features(landmarks, fps=25, video_id="wave")

    def fail(*arguments):
        raise KeyError("elbow")

    monkeypatch.setattr(gesture_kinematics, "calc_holds", fail)
    with pytest.warns(UserWarning, match="wave.*KeyError"):
        failed = gesture_kinematics.compute_kinematic_features(landmarks, fps=25, video_id="wave")
    assert all(np.isnan(getattr(failed, name)) for name in HOLD_FEATURES)
    assert failed.duration == normal.duration and failed.volume == normal.volume  # the rest is still calculated
