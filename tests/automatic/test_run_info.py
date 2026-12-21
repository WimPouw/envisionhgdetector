"""What is recorded about a training run. The GPU is made up."""

import subprocess

import tensorflow as tf
from envision_training import reproducibility
from envision_training.reproducibility import get_run_info


def test_run_info(tmp_path):
    dataset = tmp_path / "data_v1.npz"
    dataset.write_bytes(b"1")
    info = get_run_info(str(dataset))
    assert info["gpu_count"] == 0 and info["gpu_devices"] == []
    assert info["cpu_cores"] > 0 and info["ram_gb"] > 0
    assert info["git_commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert info["dataset_file"] == "data_v1.npz"
    assert info["dataset_sha256"] == "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b"
    assert get_run_info(str(tmp_path / "missing.npz"))["dataset_sha256"] == "unknown"


def test_gpu(monkeypatch):
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda kind: ["gpu"])
    monkeypatch.setattr(tf.config.experimental, "get_device_details", lambda gpu: {"device_name": "Fast GPU"})
    monkeypatch.setattr(reproducibility, "_run", lambda *command: "Old GPU, 100 MiB, 1.2\nFast GPU, 200 MiB, 1.2")
    info = reproducibility._get_gpu_info()
    assert (info["gpu_devices"], info["gpu_memory"], info["gpu_driver_version"]) == (["Fast GPU"], ["200 MiB"], "1.2")

    monkeypatch.setattr(reproducibility, "_run", lambda *command: None)  # no nvidia-smi
    assert reproducibility._get_gpu_info()["gpu_memory"] == ["unknown"]
