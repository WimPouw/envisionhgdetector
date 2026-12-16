from pathlib import Path
from typing import Optional

from .config_schema import CNN_B_Config, CNNConfig, LGBMConfig, LIGHTGBM_Config, Thresholds
from .state import ModelNames

PRE_BUILT_MODELS_DIR = Path(__file__).parent / "pre_built_models"

DEFAULT_CONFIGS = {
    ModelNames.CNN_B: "best_cnn_b_config.yaml",
    ModelNames.LIGHTGBM: "best_lgbm_config.yaml",
}
DEFAULT_WEIGHTS = {
    ModelNames.CNN_B: "best_cnn_b.h5",
    ModelNames.LIGHTGBM: "best_lightgbm.pkl",
}
# class that reads the config file, class the model receives
CONFIG_CLASSES = {
    ModelNames.CNN_B: (CNNConfig, CNN_B_Config),
    ModelNames.LIGHTGBM: (LGBMConfig, LIGHTGBM_Config),
}


def load_model_config(
    model_name: str,
    thresholds: Thresholds,
    config_path: Optional[str | Path] = None,
    weights_path: Optional[str | Path] = None,
) -> CNN_B_Config | LIGHTGBM_Config:
    """Build the inference config of a model. Without paths, the shipped model is used."""
    config_path = Path(config_path or PRE_BUILT_MODELS_DIR / DEFAULT_CONFIGS[model_name])
    weights_path = Path(weights_path or PRE_BUILT_MODELS_DIR / DEFAULT_WEIGHTS[model_name])
    print(f"Using config path: {config_path}")
    print(f"Using weights path: {weights_path}")

    if not config_path.exists():
        raise FileNotFoundError(f"Config file {config_path} does not exist.")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file {weights_path} does not exist.")

    file_class, model_class = CONFIG_CLASSES[model_name]
    return model_class(file_class.from_yaml(config_path), weights_path, thresholds)
