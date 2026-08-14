import numpy as np

from src.cv.keypoints import FEATURE_DIM, HAND_DIMS, N_POSE, POSE_DIMS
from src.training.preprocessing import normalize_sequence, pad_or_truncate


def _dummy_seq(t: int) -> np.ndarray:
    seq = np.random.rand(t, FEATURE_DIM).astype(np.float32)
    pose = seq[:, :POSE_DIMS].reshape(t, N_POSE, 4)
    # place shoulders/hips at fixed, distinct positions so scale != 0
    pose[:, 11, :2] = [0.4, 0.3]  # left shoulder
    pose[:, 12, :2] = [0.6, 0.3]  # right shoulder
    pose[:, 23, :2] = [0.4, 0.6]  # left hip
    pose[:, 24, :2] = [0.6, 0.6]  # right hip
    seq[:, :POSE_DIMS] = pose.reshape(t, -1)
    return seq


def test_normalize_sequence_centers_on_shoulders():
    seq = _dummy_seq(5)
    out = normalize_sequence(seq)
    pose = out[:, :POSE_DIMS].reshape(5, N_POSE, 4)
    mid_shoulder = (pose[:, 11, :2] + pose[:, 12, :2]) / 2.0
    assert np.allclose(mid_shoulder, 0.0, atol=1e-5)


def test_normalize_sequence_empty():
    seq = np.zeros((0, FEATURE_DIM), dtype=np.float32)
    out = normalize_sequence(seq)
    assert out.shape == (0, FEATURE_DIM)


def test_pad_or_truncate_pads_short_sequence():
    seq = _dummy_seq(10)
    out, mask = pad_or_truncate(seq, 20)
    assert out.shape == (20, FEATURE_DIM)
    assert mask.sum() == 10
    assert mask[:10].all() and not mask[10:].any()


def test_pad_or_truncate_truncates_long_sequence():
    seq = _dummy_seq(50)
    out, mask = pad_or_truncate(seq, 20)
    assert out.shape == (20, FEATURE_DIM)
    assert mask.all()


def test_pad_or_truncate_exact_length():
    seq = _dummy_seq(20)
    out, mask = pad_or_truncate(seq, 20)
    assert np.array_equal(out, seq)
    assert mask.all()
