"""
Ties together boundary detection + the trained model + gloss-to-sentence
into one stateful "translation session" reused by both the upload-video
REST endpoint (fed all frames at once) and the live WebSocket endpoint
(fed frames one at a time as they arrive).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.inference.boundary import BoundarySegmenter
from src.inference.predictor import MIN_DISPLAY_CONFIDENCE, SignPredictor, get_predictor
from src.nlp.gloss_to_text import glosses_to_sentence


@dataclass
class TranslationSession:
    predictor: SignPredictor = field(default_factory=get_predictor)
    segmenter: BoundarySegmenter = field(default_factory=BoundarySegmenter)
    frame_idx: int = 0
    raw_glosses: list = field(default_factory=list)

    def process_frame(self, frame_vec: np.ndarray, hand_detected: bool):
        """Feed one frame. Returns (event, prediction_or_none)."""
        event, closed_window = self.segmenter.step(frame_vec, hand_detected)
        start_frame = self.frame_idx - (closed_window.shape[0] if closed_window is not None else 0)
        self.frame_idx += 1

        prediction = None
        if event == "end" and closed_window is not None:
            sign, conf, _ = self.predictor.predict_window(closed_window)
            if conf >= MIN_DISPLAY_CONFIDENCE:
                prediction = {"sign": sign, "confidence": conf}
                self.raw_glosses.append(
                    {
                        "sign": sign,
                        "confidence": conf,
                        "start_frame": start_frame,
                        "end_frame": self.frame_idx,
                    }
                )
        return event, prediction

    @property
    def sequence(self) -> list[str]:
        return [g["sign"] for g in self.raw_glosses]

    @property
    def sentence(self) -> str:
        return glosses_to_sentence(self.sequence)

    def reset(self):
        self.segmenter.reset()
        self.frame_idx = 0
        self.raw_glosses = []


def process_full_video(seq: np.ndarray, hand_mask: np.ndarray) -> TranslationSession:
    """Run an entire pre-extracted (T, F) sequence through a fresh session
    (used by the upload-video endpoint, where all frames are already known).
    """
    session = TranslationSession()
    for i in range(seq.shape[0]):
        session.process_frame(seq[i], bool(hand_mask[i]))
    return session
