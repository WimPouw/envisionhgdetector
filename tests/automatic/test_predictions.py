"""From the results of a model to the table of predictions and the segments."""

import numpy as np
import pandas as pd
import pytest

from envisionhgdetector.state import Labels
from envisionhgdetector.utils import create_features_per_frame, create_predictions, create_segments, postprocess_labels, postprocess_predictions

G, N = Labels.GESTURE, Labels.NOGESTURE


def to_labels(text):
    """"G.G" -> Gesture, NoGesture, Gesture"""
    return [G if letter == "G" else N for letter in text]


def to_text(labels):
    return "".join("G" if label == G else "." for label in labels)


def test_one_row_per_video_frame():
    # The model used frames 0, 2, 4 and 6, and frames 0 and 6 have no result, e.g. no person
    table = create_predictions(
        n_frames=8, fps=4, frame_step=2, frame_indices=[2, 4], labels=[G, N], gesture_probabilities=[0.75, 0.25]
    )
    assert table.frame_index.tolist() == list(range(8))
    assert table.timestamp.tolist() == [frame / 4 for frame in range(8)]
    # skipped frames get the result of the used frame before them, also if it has none
    assert to_text(table.prediction) == "..GG...."
    assert table.prediction_available.tolist() == [False, False, True, True, True, True, False, False]
    nan = np.nan
    np.testing.assert_array_equal(table.gesture_confidence, [nan, nan, 0.75, 0.75, 0.25, 0.25, nan, nan])
    np.testing.assert_array_equal(table.no_gesture_confidence, [nan, nan, 0.25, 0.25, 0.75, 0.75, nan, nan])
    np.testing.assert_array_equal(table.confidence, [nan, nan, 0.75, 0.75, 0.75, 0.75, nan, nan])


def test_features_have_one_row_per_video_frame():
    # the first two frames and frame 4 have no features
    features = create_features_per_frame([[2, 2], [3, 3], [5, 5]], frame_indices=[2, 3, 5], n_frames=6, n_features=2)
    nan = np.nan
    np.testing.assert_array_equal(features, [[nan, nan], [nan, nan], [2, 2], [3, 3], [nan, nan], [5, 5]])
    assert np.isnan(create_features_per_frame([], [], n_frames=6, n_features=2)).all()  # no person in the video


def test_clip_gets_the_features_of_its_own_frames(tmp_path):
    from envisionhgdetector.analysis.segments import _cut_features

    path = tmp_path / "kid_features.npy"
    np.save(path, np.arange(10.0).reshape(-1, 1))  # the value is the frame number
    segments = pd.DataFrame([{
        "segment_idx": 1, "start_time": 0.7, "end_time": 0.9, "prediction": G, "start_frame_idx": 7, "end_frame_idx": 9,
    }])
    _cut_features(segments, path, tmp_path, "kid", None)
    clip, = (tmp_path / "videos").rglob("*_features.npy")
    assert np.load(clip).ravel().tolist() == [7, 8, 9]  # also up to the last frame of the video


@pytest.mark.parametrize("before, after", [
    ("", ""),
    ("......", "......"),
    ("GGG..GGG", "GGGGGGGG"),  # gap of 3 s from the last to the next Gesture frame: joined
    ("GGG...GGG", "GGG...GGG"),  # 4 s: not joined
    ("..GG...", "......."),  # 1 s long: removed
    ("..GGG..", "..GGG.."),  # 2 s long: kept
    ("G..G...", "GGGG..."),  # joined first, so long enough
])
def test_join_then_remove(before, after):
    timestamps = range(len(before))  # one frame per second
    assert to_text(postprocess_labels(to_labels(before), timestamps, min_gap_s=3, min_length_s=2)) == after


def test_postprocessing_keeps_the_label_of_the_model():
    probabilities = [0.75, 0.25, np.nan, 0.75, 0.25, 0.25, 0.25, 0.75]
    table = create_predictions(8, 1, 1, range(8), to_labels("G..G...G"), probabilities)
    result = postprocess_predictions(table, min_gap_s=3, min_length_s=2)

    assert to_text(result.raw_prediction) == "G..G...G"
    assert to_text(result.prediction) == "GGGG...."
    # confidence is the probability of the label in the same row, also where the label changed
    np.testing.assert_array_equal(result.confidence, [0.75, 0.25, np.nan, 0.75, 0.75, 0.75, 0.75, 0.25])
    np.testing.assert_array_equal(result.gesture_confidence, probabilities)
    assert to_text(table.prediction) == "G..G...G"  # the given table does not change


def test_one_segment_per_run():
    table = create_predictions(8, 4, 1, range(8), to_labels(".GGG...G"), [0.5] * 8)
    segments = create_segments(table)
    assert segments.segment_idx.tolist() == [1, 2]
    assert segments.start_frame_idx.tolist() == [1, 7]
    assert segments.end_frame_idx.tolist() == [3, 7]
    assert segments.start_time.tolist() == [0.25, 1.75]
    assert segments.end_time.tolist() == [0.75, 1.75]
    assert segments.duration.tolist() == [0.5, 0]


def test_no_segments_keeps_the_columns():
    table = create_predictions(3, 25, 1, [], [], [])
    segments = create_segments(table)
    assert len(segments) == 0
    assert "start_time" in segments.columns
