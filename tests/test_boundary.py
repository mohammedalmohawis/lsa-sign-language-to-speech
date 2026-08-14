import numpy as np

from src.cv.keypoints import FEATURE_DIM, HAND_DIMS, POSE_DIMS
from src.inference.boundary import BoundarySegmenter, hand_motion_energy


def _frame(hand_x: float) -> np.ndarray:
    v = np.zeros(FEATURE_DIM, dtype=np.float32)
    # move every landmark's x-coordinate in the left-hand block together,
    # like a hand translating across the frame (moving a single landmark
    # would be diluted to near-zero by the mean over all 21 landmarks).
    v[POSE_DIMS : POSE_DIMS + HAND_DIMS : 3] = hand_x
    return v


def test_hand_motion_energy_zero_when_static():
    a = _frame(0.5)
    b = _frame(0.5)
    assert hand_motion_energy(a, b) == 0.0


def test_hand_motion_energy_positive_when_moving():
    a = _frame(0.5)
    b = _frame(0.6)
    assert hand_motion_energy(a, b) > 0.0


def test_segmenter_emits_start_then_end_for_move_then_rest():
    seg = BoundarySegmenter(motion_threshold=0.01, min_rest_frames=3, min_sign_frames=2)
    events = []
    # moving frames (hand sweeps across x)
    xs = [0.1 * i for i in range(8)]
    for x in xs:
        ev, window = seg.step(_frame(x), hand_detected=True)
        events.append(ev)
    # then rest frames (no movement) to close the window
    closed = None
    for _ in range(5):
        ev, window = seg.step(_frame(xs[-1]), hand_detected=True)
        if ev == "end":
            closed = window
            break
    assert "start" in events
    assert closed is not None
    assert closed.shape[0] >= 2


def test_segmenter_no_event_when_never_moving():
    seg = BoundarySegmenter(motion_threshold=0.01, min_rest_frames=3, min_sign_frames=2)
    events = [seg.step(_frame(0.5), hand_detected=True)[0] for _ in range(10)]
    assert all(e is None for e in events)
