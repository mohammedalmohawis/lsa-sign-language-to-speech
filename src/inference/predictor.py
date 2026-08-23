"""
Loads the trained checkpoint once and exposes a single `predict_window`
call used by both the upload-video pipeline and the live WebSocket
pipeline, so both paths run the exact same real inference code path
(no separate "demo" prediction logic anywhere).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.temporal_model import build_model
from src.training.preprocessing import normalize_sequence, pad_or_truncate

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = ROOT / "models_saved" / "best.pt"

MIN_DISPLAY_CONFIDENCE = 0.55


class SignPredictor:
    def __init__(self, ckpt_path: Path = CKPT_PATH, device: str = "cpu"):
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {ckpt_path}. Run src/training/train.py first."
            )
        self.device = torch.device(device)
        # weights_only=True blocks ordinary pickle-based code execution from a
        # malicious checkpoint, but isn't a complete guarantee on the pinned
        # torch==2.2.2: CVE-2025-32434 and CVE-2026-24747 both bypass it,
        # fixed in torch 2.6.0 and 2.10.0 respectively, so protection from
        # both requires torch 2.10.0, which requires Python 3.10+ — out of
        # scope for this fix. Kept as defense-in-depth: best.pt is a
        # repo-committed artifact from this project's own training pipeline,
        # never untrusted input.
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.class_to_name = {int(k): v for k, v in ckpt["class_to_name"].items()}
        self.target_len = ckpt["target_len"]
        self.model = build_model(ckpt["arch"], input_dim=ckpt["input_dim"], n_classes=ckpt["n_classes"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.arch = ckpt["arch"]
        self.val_acc_at_save = ckpt.get("val_acc")

    @torch.no_grad()
    def predict_window(self, seq: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Classify one keypoint sequence window. Returns (sign_name, confidence, all_probs)."""
        norm = normalize_sequence(seq.astype(np.float32))
        padded, mask = pad_or_truncate(norm, self.target_len)
        x = torch.from_numpy(padded).float().unsqueeze(0).to(self.device)
        m = torch.from_numpy(mask).bool().unsqueeze(0).to(self.device)
        logits = self.model(x, m)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        idx = int(probs.argmax())
        return self.class_to_name[idx], float(probs[idx]), probs

    def supported_signs(self) -> list[str]:
        return [self.class_to_name[i] for i in range(len(self.class_to_name))]


_predictor_singleton: SignPredictor | None = None


def get_predictor() -> SignPredictor:
    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = SignPredictor()
    return _predictor_singleton
