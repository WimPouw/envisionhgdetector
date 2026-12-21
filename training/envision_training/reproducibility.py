"""Reproducibility utilities — seed fixing, environment logging."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from .data import normalize_path

UNKNOWN = "unknown"


def set_seeds(seed: int) -> None:
    """Set all random seeds (Python, NumPy and TensorFlow), so that the same training gives the same model.

    tf.random.set_seed is not enough: the start weights of the CNN would still be random.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def _run(*command: str) -> Optional[str]:
    """Return the output of a command in the folder of this file, or None if it cannot be run."""
    try:
        return subprocess.run(
            command, cwd=Path(__file__).parent, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _get_cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():  # only on Linux
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or UNKNOWN


def _get_gpu_info() -> Dict[str, Any]:
    """Return the GPUs that this run can use, see CUDA_VISIBLE_DEVICES."""
    import tensorflow as tf

    names = [
        tf.config.experimental.get_device_details(gpu).get("device_name", UNKNOWN)
        for gpu in tf.config.list_physical_devices("GPU")
    ]
    info: Dict[str, Any] = {"gpu_count": len(names), "gpu_devices": names}
    if names:
        # nvidia-smi lists all GPUs of the computer, maybe in another order, so look them up by name
        output = _run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader") or ""
        details = {row[0]: row[1:] for row in (line.split(", ") for line in output.splitlines()) if len(row) == 3}
        info["gpu_memory"] = [details.get(name, (UNKNOWN, UNKNOWN))[0] for name in names]
        info["gpu_driver_version"] = details.get(names[0], (UNKNOWN, UNKNOWN))[1]
        build = tf.sysconfig.get_build_info()
        info["cuda_version"] = build.get("cuda_version", UNKNOWN)
        info["cudnn_version"] = build.get("cudnn_version", UNKNOWN)
    return info


def _get_git_info() -> Dict[str, Any]:
    changes = _run("git", "status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _run("git", "rev-parse", "HEAD") or UNKNOWN,
        "git_uncommitted_changes": UNKNOWN if changes is None else bool(changes),
    }


@lru_cache
def _hash_file(path: Path, modified: float) -> str:
    """Return the SHA-256 hash. modified is the time of the last change, so a changed file is read again."""
    sha = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            sha.update(block)
    return sha.hexdigest()


def get_run_info(npz_path: str) -> Dict[str, Any]:
    """Return what is needed to trace a model to its training run: computer, versions, code and dataset.

    A value that cannot be found out is "unknown", so that training does not stop.
    """
    import lightgbm
    import numpy
    import psutil
    import tensorflow

    path = normalize_path(npz_path)
    info: Dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu": _get_cpu_name(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3),
        **_get_gpu_info(),
        "numpy_version": numpy.__version__,
        "tensorflow_version": tensorflow.__version__,
        "lightgbm_version": lightgbm.__version__,
        **_get_git_info(),
        "dataset_file": path.name,
        "dataset_sha256": _hash_file(path, path.stat().st_mtime) if path.exists() else UNKNOWN,
    }
    wandb = sys.modules.get("wandb")  # only imported if the run is logged
    if wandb is not None:
        info["wandb_version"] = wandb.__version__
        if wandb.run is not None:
            info["wandb_run"] = f"{wandb.run.project}/{wandb.run.id}"  # without the account: the config is shipped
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
