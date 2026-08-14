"""
MediaPipe-based keypoint extraction for the sign-recognition pipeline.

Pipeline stage: Camera/Video -> Person & Hand Detection -> Hand/Pose Keypoints.

Uses MediaPipe Holistic to obtain pose (33 landmarks) and both-hand
(21 landmarks each) keypoints per frame. Face mesh is intentionally
excluded from the model's feature vector (privacy + dimensionality),
but face detection presence is still reported since MediaPipe Holistic
implicitly does person/face detection to locate the pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

N_POSE = 33
N_HAND = 21
POSE_DIMS = N_POSE * 4  # x, y, z, visibility
HAND_DIMS = N_HAND * 3  # x, y, z
FEATURE_DIM = POSE_DIMS + HAND_DIMS * 2  # pose + left hand + right hand


@dataclass
class FrameKeypoints:
    pose: np.ndarray  # (33, 4) or zeros if missing
    left_hand: np.ndarray  # (21, 3) or zeros if missing
    right_hand: np.ndarray  # (21, 3) or zeros if missing
    pose_detected: bool
    left_hand_detected: bool
    right_hand_detected: bool
    face_detected: bool

    def to_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.pose.flatten(), self.left_hand.flatten(), self.right_hand.flatten()]
        ).astype(np.float32)


def _landmarks_to_array(landmark_list, n, with_visibility: bool) -> np.ndarray:
    if landmark_list is None:
        width = 4 if with_visibility else 3
        return np.zeros((n, width), dtype=np.float32)
    pts = []
    for lm in landmark_list.landmark:
        if with_visibility:
            pts.append([lm.x, lm.y, lm.z, lm.visibility])
        else:
            pts.append([lm.x, lm.y, lm.z])
    return np.array(pts, dtype=np.float32)


#  MediaPipe's per-frame cost scales with pixel count; LSA64 source video is
#  1920x1080 which is far more resolution than hand/pose detection needs and
#  makes CPU extraction impractically slow (~7-10s/video at full res). Every
#  frame is downscaled to this width before detection, applied identically
#  here for batch dataset extraction, uploaded-video inference, and the live
#  webcam stream, so there is no train/serve resolution mismatch.
PROCESS_MAX_WIDTH = 480


class KeypointExtractor:
    """Thin wrapper around MediaPipe Holistic for a single video/stream."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 0,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._holistic = mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> tuple[FrameKeypoints, "mp.solutions.holistic.Holistic"]:
        """Run detection on a single BGR frame (as returned by cv2.VideoCapture)."""
        import cv2

        h, w = frame_bgr.shape[:2]
        if w > PROCESS_MAX_WIDTH:
            scale = PROCESS_MAX_WIDTH / w
            frame_bgr = cv2.resize(frame_bgr, (PROCESS_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._holistic.process(rgb)

        pose = _landmarks_to_array(results.pose_landmarks, N_POSE, with_visibility=True)
        left_hand = _landmarks_to_array(results.left_hand_landmarks, N_HAND, with_visibility=False)
        right_hand = _landmarks_to_array(results.right_hand_landmarks, N_HAND, with_visibility=False)

        kp = FrameKeypoints(
            pose=pose,
            left_hand=left_hand,
            right_hand=right_hand,
            pose_detected=results.pose_landmarks is not None,
            left_hand_detected=results.left_hand_landmarks is not None,
            right_hand_detected=results.right_hand_landmarks is not None,
            face_detected=results.face_landmarks is not None,
        )
        return kp, results

    def draw(self, frame_bgr: np.ndarray, results) -> np.ndarray:
        """Draw pose + hand overlays on a copy of the frame for visualization."""
        annotated = frame_bgr.copy()
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                annotated, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
            )
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            )
        return annotated

    def close(self):
        self._holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def extract_video_sequence(
    video_path: str,
    max_frames: int | None = None,
    extractor: "KeypointExtractor | None" = None,
    frame_stride: int = 1,
) -> tuple[np.ndarray, dict]:
    """Extract a (T, FEATURE_DIM) keypoint sequence from a video file.

    Returns the sequence array plus metadata (fps, n_frames_read,
    n_frames_with_any_hand) for logging/QA during dataset extraction.

    Pass an existing `extractor` when processing many videos in a loop
    (e.g. scripts/extract_landmarks.py) to avoid paying MediaPipe's model
    load cost on every single video.

    `frame_stride` skips frames (keeps every Nth). MediaPipe's per-frame
    cost (~40ms on CPU) is the actual bottleneck, not video decoding or
    resolution — measured directly, resizing alone barely moved it. LSA64
    is a 60fps source; isolated hand signs don't need that much temporal
    density, so subsampling trades unneeded frame rate for tractable
    extraction time without changing what the sign "looks like" to the
    downstream temporal model (which pads/truncates to a fixed length
    anyway). The same stride should be used consistently between dataset
    extraction and served inference to avoid train/serve skew.
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    frames = []
    n_with_hand = 0

    owns_extractor = extractor is None
    if owns_extractor:
        extractor = KeypointExtractor()
    try:
        idx = 0
        read_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if read_idx % frame_stride != 0:
                read_idx += 1
                continue
            read_idx += 1
            kp, _ = extractor.process(frame)
            frames.append(kp.to_vector())
            if kp.left_hand_detected or kp.right_hand_detected:
                n_with_hand += 1
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break
    finally:
        cap.release()
        if owns_extractor:
            extractor.close()

    seq = np.stack(frames, axis=0) if frames else np.zeros((0, FEATURE_DIM), dtype=np.float32)
    meta = {
        "fps": fps,
        "effective_fps": fps / frame_stride if fps else 0.0,
        "frame_stride": frame_stride,
        "n_frames": seq.shape[0],
        "n_frames_with_hand": n_with_hand,
    }
    return seq, meta
