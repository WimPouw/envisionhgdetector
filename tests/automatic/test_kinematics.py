"""Kinematic features of a gesture, from made-up landmarks."""

import numpy as np
import pytest

from envisionhgdetector.analysis import gesture_kinematics
from envisionhgdetector.analysis.kinematics import calc_holds
from envisionhgdetector.analysis.mapping import joint_map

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


@pytest.mark.parametrize("fps", [25, 50])
def test_hold_durations_are_in_seconds(fps):
    still, moving = [0.0] * 10, [1.0] * 5  # elbow and wrist: 10 frames still, 5 moving, 20 still
    positions = np.cumsum(still + moving + still * 2)
    landmarks = np.zeros((len(positions) + 1, 33, 3))
    landmarks[1:, 14, 0] = landmarks[1:, 16, 0] = positions
    joints = {name: list(landmarks[:, index]) for name, index in joint_map.items()}
    count, total, average = calc_holds(joints, [0], [0], fps, "R")
    assert (count, total, average) == (2, 30 / fps, 15 / fps)
