"""The engineered feature set: 100 values per window, computed from world landmarks."""

import numpy as np

from .landmarks import (
    ARM_AND_FINGER_INDICES,
    ARM_INDICES,
    LANDMARK_DIMENSIONS,
    LEFT_WRIST_INDEX,
    NUM_UPPER_BODY_LANDMARKS,
    NUM_WORLD_FEATURES,
    RIGHT_WRIST_INDEX,
)

# Unless the name says otherwise, a value is the mean over the window. The names starting with
# "vis_current" are from an older version that used the last frame of the window.
ENGINEERED_FEATURE_NAMES = (
    # 1. Current pose (18)
    [f"{joint}_{axis}" for joint in ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"] for axis in ["x", "y", "z"]]
    # 2. Velocity (20)
    + [f"vel_{joint}_{axis}" for joint in ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"] for axis in ["x", "y", "z"]]
    + ["l_wrist_speed", "r_wrist_speed"]
    # 3. Wrist ranges (6)
    + [f"range_{wrist}_{axis}" for wrist in ["l_wrist", "r_wrist"] for axis in ["x", "y", "z"]]
    # 4. Finger features (18)
    + [f"l_{finger}_{axis}" for finger in ["pinky", "index", "thumb"] for axis in ["x", "y", "z"]]
    + [f"r_{finger}_{axis}" for finger in ["pinky", "index", "thumb"] for axis in ["x", "y", "z"]]
    # 5. Finger distances (6)
    + ["l_pinky_thumb", "l_index_thumb", "l_pinky_index", "r_pinky_thumb", "r_index_thumb", "r_pinky_index"]
    # 6. Wrist acceleration (2)
    + ["l_wrist_accel", "r_wrist_accel"]
    # 7. Trajectory smoothness (2)
    + ["l_wrist_smoothness", "r_wrist_smoothness"]
    # 8. Wrist height (2)
    + ["l_wrist_height", "r_wrist_height"]
    # 9. Wrist spread (1)
    + ["wrist_spread"]
    # 10. Arm extension (2)
    + ["l_arm_extension", "r_arm_extension"]
    # 11. Total motion (1)
    + ["total_motion"]
    # 12. Position symmetry (1)
    + ["position_symmetry"]
    # 13. Motion asymmetry (1)
    + ["motion_asymmetry"]
    # 14. Visibility (20)
    + [f"vis_current_{lm}" for lm in ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb"]]
    + [f"vis_mean_{lm}" for lm in ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]]
    + ["vis_min_l_wrist", "vis_min_r_wrist"]
)
NUM_ENGINEERED_FEATURES = len(ENGINEERED_FEATURE_NAMES)


def extract_engineered(video: np.ndarray, window_length: int, stride: int) -> np.ndarray:
    """Compute the features of all windows of a video in one pass.

    Args:
        video: World features of shape (n_frames, 92).
        window_length: Number of frames per window.
        stride: Step between windows.

    Returns:
        Array of shape (n_windows, 100). Incomplete windows are left out, so a video
        shorter than one window gives shape (0, 100).
    """
    if stride < 1:
        raise ValueError("stride must be a positive integer.")

    video = np.asarray(video)
    if video.ndim != 2 or video.shape[1] != NUM_WORLD_FEATURES:
        raise ValueError(f"video must have shape (n_frames, {NUM_WORLD_FEATURES}).")
    n_frames = len(video)
    if n_frames < window_length:
        return np.empty((0, NUM_ENGINEERED_FEATURES), dtype=np.float32)

    seq_4d = video.reshape(n_frames, NUM_UPPER_BODY_LANDMARKS, len(LANDMARK_DIMENSIONS))
    seq_3d = seq_4d[:, :, :3]       # (n_frames, 23, 3)
    visibility = seq_4d[:, :, 3]     # (n_frames, 23)

    # Key joints: (n_frames, 6, 3) → (n_frames, 18)
    key_joints = seq_3d[:, ARM_INDICES, :]
    kj_flat = key_joints.reshape(n_frames, -1)

    # Window start indices
    starts = np.arange(0, n_frames - window_length + 1, stride)
    n_windows = len(starts)
    if n_windows == 0:
        return np.empty((0, NUM_ENGINEERED_FEATURES), dtype=np.float32)

    # End frame of each window (the "current" frame)
    ends = starts + window_length - 1  # (n_windows,)

    # Pre-allocate output
    out = np.zeros((n_windows, NUM_ENGINEERED_FEATURES), dtype=np.float32)

    def window_mean(arr):
        '''
            mean over window for any per-frame array (n_frames, feat_dim)
            cumsum is implemented for performance
            extra frames (if remaining_frames < window_length) are dropped
            Returns (n_windows, feat_dim)
        '''
        cumsum = np.vstack([np.zeros((1, arr.shape[1])), np.cumsum(arr, axis=0)])
        return (cumsum[ends + 1] - cumsum[starts]) / window_length

    # --- 1. Current pose (18)
    out[:, 0:18] = window_mean(kj_flat)

    # --- 2. Velocity (20) --- only transitions inside each window ---
    # Mean signed velocity can cancel; mean speed retains motion magnitude.
    out[:, 18:36] = (kj_flat[ends] - kj_flat[starts]) / (window_length - 1)
    frame_vels = np.diff(kj_flat, axis=0)
    wrist_speeds = np.column_stack([
        np.linalg.norm(frame_vels[:, 12:15], axis=1),
        np.linalg.norm(frame_vels[:, 15:18], axis=1),
    ])
    speed_sums = np.vstack([np.zeros((1, 2)), np.cumsum(wrist_speeds, axis=0)])
    out[:, 36:38] = (speed_sums[ends] - speed_sums[starts]) / (window_length - 1)

    # --- 3. Wrist ranges (6) ---
    # Sliding window view: (n_all_windows, window_length, 6) then take strided subset
    wrist_data = kj_flat[:, 12:18]  # (n_frames, 6)
    if window_length >= 3:
        wrist_windows = np.lib.stride_tricks.sliding_window_view(wrist_data, window_length, axis=0)  # (n_valid, 6, window_length)
        wrist_windows = wrist_windows[starts]  # (n_windows, 6, window_length)
        out[:, 38:44] = np.ptp(wrist_windows, axis=2)  # max - min per feature

    # --- 4. Finger features (18) --- mean over window ---
    # Per-frame finger positions relative to wrist
    l_wrist_seq = seq_3d[:, LEFT_WRIST_INDEX, :]   # (n_frames, 3)
    r_wrist_seq = seq_3d[:, RIGHT_WRIST_INDEX, :]

    l_has_seq = np.any(l_wrist_seq, axis=1, keepdims=True)  # (n_frames, 1)
    r_has_seq = np.any(r_wrist_seq, axis=1, keepdims=True)

    l_pinky_seq = np.where(l_has_seq, seq_3d[:, 17, :] - l_wrist_seq, 0.0)
    l_index_seq = np.where(l_has_seq, seq_3d[:, 19, :] - l_wrist_seq, 0.0)
    l_thumb_seq = np.where(l_has_seq, seq_3d[:, 21, :] - l_wrist_seq, 0.0)
    r_pinky_seq = np.where(r_has_seq, seq_3d[:, 18, :] - r_wrist_seq, 0.0)
    r_index_seq = np.where(r_has_seq, seq_3d[:, 20, :] - r_wrist_seq, 0.0)
    r_thumb_seq = np.where(r_has_seq, seq_3d[:, 22, :] - r_wrist_seq, 0.0)

    out[:, 44:47] = window_mean(l_pinky_seq)
    out[:, 47:50] = window_mean(l_index_seq)
    out[:, 50:53] = window_mean(l_thumb_seq)
    out[:, 53:56] = window_mean(r_pinky_seq)
    out[:, 56:59] = window_mean(r_index_seq)
    out[:, 59:62] = window_mean(r_thumb_seq)

    # --- 5. Finger distances (6) --- mean norm over window ---
    out[:, 62] = window_mean(np.linalg.norm(l_pinky_seq - l_thumb_seq, axis=1, keepdims=True))[:, 0]
    out[:, 63] = window_mean(np.linalg.norm(l_index_seq - l_thumb_seq, axis=1, keepdims=True))[:, 0]
    out[:, 64] = window_mean(np.linalg.norm(l_pinky_seq - l_index_seq, axis=1, keepdims=True))[:, 0]
    out[:, 65] = window_mean(np.linalg.norm(r_pinky_seq - r_thumb_seq, axis=1, keepdims=True))[:, 0]
    out[:, 66] = window_mean(np.linalg.norm(r_index_seq - r_thumb_seq, axis=1, keepdims=True))[:, 0]
    out[:, 67] = window_mean(np.linalg.norm(r_pinky_seq - r_index_seq, axis=1, keepdims=True))[:, 0]

    # --- 6. Wrist acceleration (2) --- only triples inside each window ---
    if window_length > 2:
        frame_accels = np.diff(kj_flat, n=2, axis=0)
        wrist_accels = np.column_stack([
            np.linalg.norm(frame_accels[:, 12:15], axis=1),
            np.linalg.norm(frame_accels[:, 15:18], axis=1),
        ])
        accel_sums = np.vstack([np.zeros((1, 2)), np.cumsum(wrist_accels, axis=0)])
        out[:, 68:70] = (accel_sums[ends - 1] - accel_sums[starts]) / (window_length - 2)

    # --- 7. Trajectory smoothness (2) --- std of speed over window ---
    if n_frames > 1 and window_length > 2:
        frame_vels_all = np.diff(kj_flat, axis=0)
        lw_speed = np.linalg.norm(frame_vels_all[:, 12:15], axis=1)
        rw_speed = np.linalg.norm(frame_vels_all[:, 15:18], axis=1)
        vel_win_size = window_length - 1
        if len(lw_speed) >= vel_win_size:
            lw_windows = np.lib.stride_tricks.sliding_window_view(lw_speed, vel_win_size)[starts]
            rw_windows = np.lib.stride_tricks.sliding_window_view(rw_speed, vel_win_size)[starts]
            out[:, 70] = np.std(lw_windows, axis=1)
            out[:, 71] = np.std(rw_windows, axis=1)

    # --- 8. Wrist height (y coordinate) (2) --- mean over window ---
    l_shoulder_seq = seq_3d[:, 11, :]
    r_shoulder_seq = seq_3d[:, 12, :]
    l_wrist_pos_seq = seq_3d[:, LEFT_WRIST_INDEX, :]
    r_wrist_pos_seq = seq_3d[:, RIGHT_WRIST_INDEX, :]

    l_sh_has_seq = np.any(l_shoulder_seq, axis=1, keepdims=True)
    r_sh_has_seq = np.any(r_shoulder_seq, axis=1, keepdims=True)

    l_height_seq = np.where(l_sh_has_seq, l_wrist_pos_seq[:, 1:2] - l_shoulder_seq[:, 1:2], 0.0)
    r_height_seq = np.where(r_sh_has_seq, r_wrist_pos_seq[:, 1:2] - r_shoulder_seq[:, 1:2], 0.0)
    out[:, 72] = window_mean(l_height_seq)[:, 0]
    out[:, 73] = window_mean(r_height_seq)[:, 0]

    # --- 9. Wrist spread (1) --- mean over window ---
    both_has_seq = np.any(l_wrist_seq, axis=1) & np.any(r_wrist_seq, axis=1)
    both_has_seq_2d = both_has_seq[:, None]
    spread_seq = np.where(both_has_seq_2d,
                        np.linalg.norm(l_wrist_pos_seq - r_wrist_pos_seq, axis=1, keepdims=True), 0.0)
    out[:, 74] = window_mean(spread_seq)[:, 0]

    # --- 10. Arm extension (2) --- mean over window ---
    l_ext_seq = np.where(l_sh_has_seq, np.linalg.norm(l_wrist_pos_seq - l_shoulder_seq, axis=1, keepdims=True), 0.0)
    r_ext_seq = np.where(r_sh_has_seq, np.linalg.norm(r_wrist_pos_seq - r_shoulder_seq, axis=1, keepdims=True), 0.0)
    out[:, 75] = window_mean(l_ext_seq)[:, 0]
    out[:, 76] = window_mean(r_ext_seq)[:, 0]

    # --- 11. Total motion (1) --- sum of wrist displacements over window ---
    if n_frames > 1:
        lw_disp = np.linalg.norm(np.diff(seq_3d[:, LEFT_WRIST_INDEX, :], axis=0), axis=1)
        rw_disp = np.linalg.norm(np.diff(seq_3d[:, RIGHT_WRIST_INDEX, :], axis=0), axis=1)
        total_disp = lw_disp + rw_disp # n_frames-1
        cs = np.concatenate([[0.0], np.cumsum(total_disp)])
        out[:, 77] = cs[ends] - cs[starts] # no need to do ends+1 since already offset by 1 due to total_disp being n_frames-1

    # --- 12. Position symmetry wrist (1) --- mean over window ---
    body_center_seq = (l_shoulder_seq + r_shoulder_seq) / 2
    l_rel_seq = l_wrist_pos_seq - body_center_seq
    r_rel_seq = r_wrist_pos_seq - body_center_seq
    mirror = np.array([-1, 1, 1], dtype=np.float32)
    sym_norm_seq = np.linalg.norm(l_rel_seq + r_rel_seq * mirror, axis=1, keepdims=True)
    sym_seq = np.where(both_has_seq_2d, 1.0 / (1.0 + sym_norm_seq), 0.0)
    out[:, 78] = window_mean(sym_seq)[:, 0]

    # --- 13. Motion asymmetry (1) --- mean over window ---
    if n_frames > 1:
        cs_lw = np.concatenate([[0.0], np.cumsum(lw_disp)])
        cs_rw = np.concatenate([[0.0], np.cumsum(rw_disp)])
        lm_sum = cs_lw[ends] - cs_lw[starts]
        rm_sum = cs_rw[ends] - cs_rw[starts]
        out[:, 79] = np.abs(lm_sum - rm_sum) / (lm_sum + rm_sum + 1e-6)

    # --- 14. Visibility (20) --- mean for current ---
    upper_vis = visibility[:, ARM_INDICES] # (n_frames, 6)
    out[:, 80:92] = window_mean(visibility[:, ARM_AND_FINGER_INDICES])
    out[:, 92:98] = window_mean(upper_vis)

    # Min wrist visibility over window (2)
    lw_vis = visibility[:, 15]  # (n_frames,)
    rw_vis = visibility[:, 16]
    lw_vis_win = np.lib.stride_tricks.sliding_window_view(lw_vis, window_length)[starts]
    rw_vis_win = np.lib.stride_tricks.sliding_window_view(rw_vis, window_length)[starts]
    out[:, 98] = np.min(lw_vis_win, axis=1)
    out[:, 99] = np.min(rw_vis_win, axis=1)

    return out
