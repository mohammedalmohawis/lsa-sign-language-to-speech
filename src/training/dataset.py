"""PyTorch Dataset over extracted LSA64 keypoint sequences."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.training.preprocessing import normalize_sequence, pad_or_truncate

ROOT = Path(__file__).resolve().parent.parent.parent
LANDMARKS_DIR = ROOT / "data" / "landmarks"
LABELS_PATH = ROOT / "data" / "lsa64_labels.json"


def load_label_maps():
    with open(LABELS_PATH) as f:
        raw = json.load(f)["labels"]
    # LSA64 sign_id (1-64) -> contiguous 0-indexed class index, sorted by id.
    sign_ids = sorted(int(k) for k in raw.keys())
    sign_id_to_class = {sid: i for i, sid in enumerate(sign_ids)}
    class_to_name = {i: raw[str(sid)]["name"] for sid, i in sign_id_to_class.items()}
    return sign_id_to_class, class_to_name


class SignSequenceDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        target_len: int = 60,
        augment: bool = False,
        landmarks_dir: Path = LANDMARKS_DIR,
    ):
        self.records = records
        self.target_len = target_len
        self.augment = augment
        self.landmarks_dir = Path(landmarks_dir)
        self.sign_id_to_class, self.class_to_name = load_label_maps()

    def __len__(self) -> int:
        return len(self.records)

    def _augment_seq(self, seq: np.ndarray) -> np.ndarray:
        # Small Gaussian jitter + uniform time-scale jitter (kept deliberately
        # mild: sign meaning is destroyed by aggressive spatial distortion).
        seq = seq + np.random.normal(0, 0.01, size=seq.shape).astype(np.float32)
        if np.random.rand() < 0.5 and seq.shape[0] > 10:
            keep = np.sort(
                np.random.choice(
                    seq.shape[0], size=int(seq.shape[0] * np.random.uniform(0.85, 1.0)), replace=False
                )
            )
            seq = seq[keep]
        return seq

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        seq = np.load(self.landmarks_dir / rec["npy"]).astype(np.float32)
        seq = normalize_sequence(seq)
        if self.augment:
            seq = self._augment_seq(seq)
        seq, mask = pad_or_truncate(seq, self.target_len)
        label = self.sign_id_to_class[rec["sign_id"]]
        return (
            torch.from_numpy(seq).float(),
            torch.from_numpy(mask).bool(),
            torch.tensor(label, dtype=torch.long),
        )
