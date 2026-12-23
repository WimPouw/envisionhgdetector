"""Loading the training clips and splitting them by speaker, with mock data."""

import numpy as np
import pytest
from envision_training.data import (
    Person,
    create_holdout_split,
    create_speaker_folds,
    extract_all_videos,
    extract_videos_for_speakers,
    get_annotated_frames,
    get_person,
    get_speaker_video_map,
    load_structured_dataset,
    windows_inside,
)
from envision_training.evaluation import compute_fold_metrics
from generate_mock_data import generate_mock_dataset

from envisionhgdetector.config_schema import DataConfig

LABELS = ("NoGesture", "Gesture") # why dont we import these as well?


@pytest.fixture(scope="module")
def mock_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "mock.npz"
    generate_mock_dataset(path)
    return path


def load(path, target_fps, labels=LABELS):
    return load_structured_dataset(DataConfig(npz_path=str(path), class_labels=labels, min_video_length=25, windows="all", exclude_corpora=()), target_fps)


def test_clips_have_the_frames_of_the_target_fps(mock_file):
    every_frame, at_25 = load(mock_file, None), load(mock_file, 25)
    for label in LABELS:
        clips = zip(every_frame[f"{label}_landmarks"], at_25[f"{label}_landmarks"], at_25[f"{label}_metadata"])
        for full, used, meta in clips:
            assert full.shape == (meta["n_frames"], 92)
            assert np.isfinite(full).all()
            step = 2 if meta["fps"] == 50 else 1  # 25 and 30 fps: every frame
            np.testing.assert_array_equal(used, full[::step])


def test_labels_must_match_the_file(mock_file):
    with pytest.raises(ValueError, match="labels in"):
        load(mock_file, None, labels=("Gesture",))  # the file also has NoGesture
    with pytest.raises(ValueError, match="labels in"):
        load(mock_file, None, labels=("NoGesture", "Gesture", "Move"))


def test_clip_without_fps(tmp_path):
    clips, metadata = np.empty(1, dtype=object), np.empty(1, dtype=object)
    clips[0], metadata[0] = np.zeros((30, 33, 4)), {"corpus": "a", "speaker": "b"}
    path = tmp_path / "no_fps.npz"
    np.savez(path, Gesture_landmarks=clips, Gesture_metadata=metadata)
    assert len(load(path, None, labels=("Gesture",))["Gesture_landmarks"]) == 1
    with pytest.raises(ValueError, match="no fps"):
        load(path, 25, labels=("Gesture",))


@pytest.mark.parametrize("corpus, speaker, person", [
    ("SAGA", "V9", ("SAGA", "V9")),
    ("SAGAplus", "V9K2", ("SAGA", "V9")),  # the same person from another angle
    ("GESRES", "2Clinician_id1_vid1_front", ("GESRES", "2Clinician_id1_vid1")),
    ("GESRES", "2Clinician_id1_vid1_side", ("GESRES", "2Clinician_id1_vid1")),
    ("ZHUBO", "1_2", ("ZHUBO", "all")),
    ("Ecolang", "ad01", ("Ecolang", "ad01")),
])
def test_person(corpus, speaker, person):
    assert get_person({"corpus": corpus, "speaker": speaker}) == person


def test_unknown_corpus():
    with pytest.raises(ValueError, match="Unknown corpus"):
        get_person({"corpus": "gesres", "speaker": "a"})


def test_nobody_is_on_both_sides(mock_file):
    dataset = load(mock_file, 25)
    speaker_map = get_speaker_video_map(dataset, LABELS, min_length=25)
    folds = create_speaker_folds(speaker_map, n_folds=3)
    zhubo = Person("ZHUBO", "all")
    for train, other in [*folds, create_holdout_split(speaker_map, test_ratio=0.3)]:
        assert other and zhubo in train
        assert sorted(train + other) == sorted(speaker_map)  # everyone is used once

    # everyone except ZHUBO is in validation once
    assert sorted(person for _, val in folds for person in val) == sorted(set(speaker_map) - {zhubo})


def test_holdout_is_balanced_per_corpus_and_label():
    speaker_map = {
        Person(corpus, str(i)): {"NoGesture": [0] * 10, "Gesture": [0] * 10} for corpus in ("a", "b") for i in range(10)
    }
    _, test = create_holdout_split(speaker_map, test_ratio=0.3)
    assert sorted(person.corpus for person in test) == ["a"] * 3 + ["b"] * 3


def test_too_few_people():
    speaker_map = {Person("a", "1"): {"Gesture": [0]}, Person("ZHUBO", "all"): {"Gesture": [1]}}
    with pytest.raises(ValueError, match="folds need"):
        create_speaker_folds(speaker_map, n_folds=2)
    with pytest.raises(ValueError, match="No test set"):
        create_holdout_split(speaker_map, test_ratio=0.3)


def test_extract_videos(mock_file):
    dataset = load(mock_file, 25)
    clips = extract_all_videos(dataset, LABELS, min_length=50)
    for label in LABELS:
        expected = [clip for clip in dataset[f"{label}_landmarks"] if len(clip) >= 50]
        assert 0 < len(expected) < len(dataset[f"{label}_landmarks"])
        assert len(clips.corpora[label]) == len(clips.annotated[label]) == len(expected)
        assert all(clip is other for clip, other in zip(clips.frames[label], expected, strict=True))

    clips = extract_videos_for_speakers(dataset, [Person("SAGA", "V1")], LABELS, min_length=1)
    assert clips.corpora == {"NoGesture": ["SAGA", "SAGAplus"], "Gesture": ["SAGA", "SAGAplus"]}


def test_metrics_belong_to_the_right_class():
    y_true, y_pred = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 0])
    metrics = compute_fold_metrics(y_true, y_pred, LABELS)
    assert metrics["NoGesture_accuracy"] == 0.75
    assert metrics["Gesture_accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == 0.625
    assert metrics["NoGesture_to_Gesture"] == 0.25
    assert metrics["Gesture_to_NoGesture"] == 0.5


def test_annotated_frames_and_windows():
    meta = {"fps": 10, "annotated_start": 0.3, "annotated_end": 0.6}
    assert get_annotated_frames({"fps": 10}, 10, 1) is None
    annotated = get_annotated_frames(meta, 10, 1)
    np.testing.assert_array_equal(np.flatnonzero(annotated), [3, 4, 5, 6])  # frame k is at k / fps seconds
    np.testing.assert_array_equal(np.flatnonzero(get_annotated_frames(meta, 5, 2)), [2, 3])  # at 0.4 and 0.6 s
    # windows of 3 frames start at 0, 2, 4, 6; deciding frame last (2) or middle (1)
    np.testing.assert_array_equal(windows_inside(annotated, 3, 2, deciding_frame=2), [False, True, True, False])
    np.testing.assert_array_equal(windows_inside(annotated, 3, 2, deciding_frame=1), [False, True, True, False])
    np.testing.assert_array_equal(windows_inside(annotated, 3, 1, deciding_frame=1), [False, False, True, True, True, True, False, False])
