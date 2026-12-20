"""Reproducibility utilities — seed fixing, environment logging."""

from __future__ import annotations

import platform
import sys
from typing import Any, Dict


def set_seeds(seed: int) -> None:
    """Set all random seeds (Python, NumPy and TensorFlow), so that the same training gives the same model.

    tf.random.set_seed is not enough: the start weights of the CNN would still be random.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def get_environment_info() -> Dict[str, Any]:
    """Collect environment info for logging."""
    info: Dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    try:
        import numpy as np
        info["numpy_version"] = np.__version__
    except ImportError:
        pass

    try:
        import tensorflow as tf
        info["tensorflow_version"] = tf.__version__
        gpus = tf.config.list_physical_devices("GPU")
        info["gpu_count"] = len(gpus)
        info["gpu_devices"] = [g.name for g in gpus]
    except ImportError:
        pass

    try:
        import lightgbm as lgb
        info["lightgbm_version"] = lgb.__version__
    except ImportError:
        pass

    try:
        import wandb
        info["wandb_version"] = wandb.__version__
    except ImportError:
        pass

    return info


def setup_gpu() -> None:
    """Setup GPU with memory growth to prevent OOM."""
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        if gpus:
            print(f"GPU(s) available: {[g.name for g in gpus]}")
        else:
            print("No GPU detected — training on CPU")
    except (ImportError, RuntimeError) as e:
        print(f"GPU setup note: {e}")
