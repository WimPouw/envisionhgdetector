"""Generate mock NPZ training data for pipeline testing.

Creates a small dataset with the same structure as the real
landmarks_world_92_structured_v3.npz but with random data.

Usage:
    python generate_mock_data.py
"""

from pathlib import Path

import numpy as np


def generate_mock_dataset(output_path: Path) -> None:
    """Generate mock structured dataset matching real NPZ format.

    Structure per label:
        {label}_landmarks: object array of shape (n_videos,)
            Each element is a float32 array of shape (n_frames, 92)
        {label}_metadata: object array of shape (n_videos,)
            Each element is a dict with 'corpus', 'speaker', 'video_id'
    """
    rng = np.random.default_rng(42)

    labels = ["NoGesture", "Gesture", "Move"]
    corpora = ["SAGA", "MULTISIMO", "ECOLANG", "ZHUBO"]
    num_features = 92

    # Mimic real distribution (smaller scale)
    label_video_counts = {
        "NoGesture": 40,
        "Gesture": 40,
        "Move": 10,
    }

    data = {}

    for label, n_videos in label_video_counts.items():
        landmarks_list = []
        metadata_list = []

        for i in range(n_videos):
            # Random video length between 30 and 200 frames
            n_frames = rng.integers(30, 200)

            # Random landmarks with slight class-dependent signal
            # So the models have something to learn
            base = rng.standard_normal((n_frames, num_features)).astype(np.float32)

            if label == "Gesture":
                # Add motion signal to wrist landmarks (indices 60-71)
                base[:, 60:72] += 0.5 * np.sin(
                    np.linspace(0, 4 * np.pi, n_frames)
                ).reshape(-1, 1)
            elif label == "Move":
                # Add different motion pattern
                base[:, 60:72] += 0.3 * np.cos(
                    np.linspace(0, 2 * np.pi, n_frames)
                ).reshape(-1, 1)

            # Set visibility features (last value per landmark group) to ~0.8-1.0
            for lm_idx in range(23):
                base[:, lm_idx * 4 + 3] = rng.uniform(0.7, 1.0, n_frames)

            landmarks_list.append(base)

            corpus = corpora[i % len(corpora)]
            metadata_list.append({
                "corpus": corpus,
                "speaker": f"{corpus}_speaker{i // len(corpora)}",
                "video_id": f"{corpus}_video_{label}_{i}",
            })

        data[f"{label}_landmarks"] = np.array(landmarks_list, dtype=object)
        data[f"{label}_metadata"] = np.array(metadata_list, dtype=object)

    data["feature_names"] = np.array(
        [f"landmark_{i // 4}_{'xyzv'[i % 4]}" for i in range(num_features)]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **data)

    # Print summary
    print(f"Mock dataset saved to: {output_path}")
    print(f"Size: {output_path.stat().st_size / 1024:.1f} KB")
    print()
    for label, count in label_video_counts.items():
        frames = sum(len(data[f"{label}_landmarks"][i]) for i in range(count))
        print(f"  {label}: {count} videos, {frames} frames")


if __name__ == "__main__":
    output = Path("data/landmarks_world_92_structured_v3.npz")
    generate_mock_dataset(output)
    print("\nReady to test: python train_cnn.py --mode cv --quick --no-wandb")
