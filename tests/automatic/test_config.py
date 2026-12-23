"""Config files: wrong names and values raise errors."""

import pytest
import yaml

from envisionhgdetector.config_schema import CNNConfig, LGBMConfig, Thresholds
from envisionhgdetector.default_config import DEFAULT_CONFIGS, PRE_BUILT_MODELS_DIR
from envisionhgdetector.state import ModelNames

CNN_FILE = PRE_BUILT_MODELS_DIR / DEFAULT_CONFIGS[ModelNames.CNN_B]
LGBM_FILE = PRE_BUILT_MODELS_DIR / DEFAULT_CONFIGS[ModelNames.LIGHTGBM]


@pytest.mark.parametrize("config_class, path", [(CNNConfig, CNN_FILE), (LGBMConfig, LGBM_FILE)])
def test_shipped_config_stays_the_same_when_saved(config_class, path, tmp_path):
    config = config_class.from_yaml(path)
    config.to_yaml(tmp_path / "saved.yaml")
    assert config_class.from_yaml(tmp_path / "saved.yaml") == config


def load_changed(tmp_path, section, changes=(), remove=()):
    """Load the CNN config with some values of one section changed or removed."""
    content = yaml.safe_load(CNN_FILE.read_text())
    content[section].update(changes)
    for name in remove:
        del content[section][name]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(content))
    return CNNConfig.from_yaml(path)


@pytest.mark.parametrize("section, changes, message", [
    ("features", {"set": "wrold"}, "Unknown feature set"),
    ("features", {"window_length": 0}, "window_length"),
    ("features", {"window_length": "25"}, "window_length"),
    ("features", {"target_fps": 0}, "target_fps"),
    ("features", {"target_fps": "25"}, "target_fps"),
    ("features", {"target_fps": True}, "target_fps"),
    ("model", {"preprocessing": "enhnaced"}, "preprocessing"),
    ("model", {"dropout": 0.5}, "unknown .*dropout"),
    ("data", {"exclude_corpora": "SAGA"}, "exclude_corpora"),
])
def test_wrong_value_or_name(tmp_path, section, changes, message):
    with pytest.raises(ValueError, match=message):
        load_changed(tmp_path, section, changes)


def test_missing_field(tmp_path):
    with pytest.raises(ValueError, match="missing .*target_fps"):
        load_changed(tmp_path, "features", remove=["target_fps"])


def test_older_file_without_later_fields(tmp_path):
    with pytest.warns(UserWarning, match="older than this field"):
        config = load_changed(tmp_path, "data", remove=["windows", "exclude_corpora"])
    assert config.data.windows == "all"
    assert config.data.exclude_corpora == ()


def test_feature_set_with_a_known_problem(tmp_path):
    with pytest.raises(NotImplementedError):
        load_changed(tmp_path, "features", {"set": "basic"})


def test_thresholds():
    assert Thresholds().gesture_threshold == 0.5
    assert Thresholds(gesture_threshold=0.0).gesture_threshold == 0.0  # 0 is a value, not "use the default"
    with pytest.raises(TypeError):
        Thresholds(0.5)  # must be given by name
