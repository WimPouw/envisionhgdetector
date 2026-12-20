"""Reproducibility utilities — seed fixing, environment logging, artifact hashing."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict


def set_seeds(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    import numpy as np

    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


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


def hash_file(path: Path | str) -> str:
    """Compute SHA-256 hash of a file."""
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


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
