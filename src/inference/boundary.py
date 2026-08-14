"""
Stage: Sign Sequence accumulation with boundary detection for continuous
streams (live camera or uploaded video longer than one isolated sign).

LSA64 trains on isolated single-sign clips, so continuous recognition here
is implemented as: (1) track a simple motion-energy signal from consecutive
frames' hand landmarks, (2) treat sustained low motion ("hands at rest") as
a boundary between signs, (3) buffer the frames between two rest periods as
one candidate sign window and classify it once it closes.

This is a pragmatic, clearly-documented heuristic — not a learned
segmentation model — appropriate for a fixed-vocabulary isolated-sign
system. It is documented as a limitation in docs/dataset_card.md.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.cv.keypoints import FEATURE_DIM, HAND_DIMS, N_HAND, POSE_DIMS


def hand_motion_energy(prev_vec: np.ndarray, cur_vec: np.ndarray) -> float:
    """Mean per-landmark displacement of both hands between two frames."""
    hands_prev = prev_vec[POSE_DIMS:]
    hands_cur = cur_vec[POSE_DIMS:]
    if hands_prev.shape[0] == 0:
        return 0.0
    diff = hands_cur.reshape(-1, 3)[:, :2] - hands_prev.reshape(-1, 3)[:, :2]
    return float(np.linalg.norm(diff, axis=1).mean())


@dataclass
class BoundarySegmenter:
    """Stateful segmenter: feed frames one at a time, get sign windows out."""

    motion_threshold: float = 0.008
    min_rest_frames: int = 4
    min_sign_frames: int = 6
    max_sign_frames: int = 90

    _prev_frame: np.ndarray | None = field(default=None, init=False)
    _buffer: list = field(default_factory=list, init=False)
    _rest_streak: int = field(default=0, init=False)
    _in_sign: bool = field(default=False, init=False)

    def step(self, frame_vec: np.ndarray, hand_detected: bool) -> tuple[str | None, np.ndarray | None]:
        """Feed one frame's keypoint vector.

        Returns (event, closed_window) where event is one of
        None | "start" | "end", and closed_window is the (T, F) array for a
        just-completed sign (only set when event == "end").
        """
        event = None
        closed_window = None

        energy = 0.0
        if self._prev_frame is not None:
            energy = hand_motion_energy(self._prev_frame, frame_vec)
        self._prev_frame = frame_vec

        is_moving = hand_detected and energy > self.motion_threshold

        if is_moving:
            self._rest_streak = 0
            if not self._in_sign:
                self._in_sign = True
                self._buffer = []
                event = "start"
            self._buffer.append(frame_vec)
        else:
            if self._in_sign:
                self._buffer.append(frame_vec)
                self._rest_streak += 1
                if self._rest_streak >= self.min_rest_frames or len(self._buffer) >= self.max_sign_frames:
                    if len(self._buffer) - self._rest_streak >= self.min_sign_frames:
                        closed_window = np.stack(self._buffer[: -self._rest_streak or None], axis=0)
                        event = "end"
                    self._in_sign = False
                    self._buffer = []
                    self._rest_streak = 0
            else:
                self._rest_streak += 1

        return event, closed_window

    def reset(self):
        self._prev_frame = None
        self._buffer = []
        self._rest_streak = 0
        self._in_sign = False
