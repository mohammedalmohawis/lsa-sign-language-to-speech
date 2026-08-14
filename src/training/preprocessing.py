"""
Normalization and batching utilities shared by training and inference, so
the exact same transform is applied to live/uploaded video as was applied
to the training data (a common source of train/serve skew bugs).
"""
from __future__ import annotations

import numpy as np

from src.cv.keypoints import FEATURE_DIM, HAND_DIMS, N_HAND, N_POSE, POSE_DIMS

# Pose landmark indices (MediaPipe Pose) used as a stable reference frame.
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """Make keypoints translation- and scale-invariant per frame.

    Centers each frame on the mid-point of the shoulders and scales by the
    shoulder-to-hip distance (a proxy for torso size / camera distance), so
    the model sees a person-relative signing space rather than raw pixel
    coordinates. Frames with no detected pose are left at zero (already the
    "missing" sentinel from KeypointExtractor).
    """
    if seq.shape[0] == 0:
        return seq
    out = seq.copy()
    pose = out[:, :POSE_DIMS].reshape(-1, N_POSE, 4)
    left_hand = out[:, POSE_DIMS : POSE_DIMS + HAND_DIMS].reshape(-1, N_HAND, 3)
    right_hand = out[:, POSE_DIMS + HAND_DIMS :].reshape(-1, N_HAND, 3)

    xy_pose = pose[:, :, :2]
    mid_shoulder = (xy_pose[:, LEFT_SHOULDER] + xy_pose[:, RIGHT_SHOULDER]) / 2.0
    mid_hip = (xy_pose[:, LEFT_HIP] + xy_pose[:, RIGHT_HIP]) / 2.0
    scale = np.linalg.norm(mid_shoulder - mid_hip, axis=-1, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)  # avoid div-by-zero on missing pose

    center = mid_shoulder[:, None, :]  # (T, 1, 2)
    pose[:, :, :2] = (xy_pose - center) / scale[:, None, :]
    left_hand[:, :, :2] = (left_hand[:, :, :2] - center) / scale[:, None, :]
    right_hand[:, :, :2] = (right_hand[:, :, :2] - center) / scale[:, None, :]

    out[:, :POSE_DIMS] = pose.reshape(seq.shape[0], -1)
    out[:, POSE_DIMS : POSE_DIMS + HAND_DIMS] = left_hand.reshape(seq.shape[0], -1)
    out[:, POSE_DIMS + HAND_DIMS :] = right_hand.reshape(seq.shape[0], -1)
    return out


def pad_or_truncate(seq: np.ndarray, target_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad with zeros or truncate (center crop) to a fixed length T.

    Returns (array of shape (T, F), boolean mask of shape (T,)).
    """
    t = seq.shape[0]
    if t == target_len:
        return seq, np.ones(t, dtype=bool)
    if t > target_len:
        start = (t - target_len) // 2
        return seq[start : start + target_len], np.ones(target_len, dtype=bool)
    pad = np.zeros((target_len - t, seq.shape[1]), dtype=seq.dtype)
    mask = np.concatenate([np.ones(t, dtype=bool), np.zeros(target_len - t, dtype=bool)])
    return np.concatenate([seq, pad], axis=0), mask


assert FEATURE_DIM > 0  # sanity import check
