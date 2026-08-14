"""
Build a signer-independent train/val/test split from data/landmarks/manifest.jsonl.

Split policy (see docs/dataset_card.md): train on signers 1-7, validate on
signer 8, test on signers 9-10. This measures generalization to signers the
model has never seen, which is the realistic deployment scenario, instead
of the optimistic (and misleading) numbers you get from randomly shuffling
individual clips across signers.

Clips whose hand-detection rate is suspiciously low (MediaPipe failed to
track a hand in most frames -> likely subject out of frame / occlusion) are
dropped and logged, since training on them would just teach the model to
guess.
"""
from __future__ import annotations

import json
from pathlib import Path

MIN_HAND_DETECTION_RATE = 0.3

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "landmarks" / "manifest.jsonl"
OUT = ROOT / "data" / "splits" / "split_manifest.json"

TRAIN_SIGNERS = set(range(1, 8))
VAL_SIGNERS = {8}
TEST_SIGNERS = {9, 10}


def main():
    records = []
    with open(MANIFEST) as f:
        for line in f:
            records.append(json.loads(line))

    dropped = [r for r in records if r["hand_detection_rate"] < MIN_HAND_DETECTION_RATE]
    kept = [r for r in records if r["hand_detection_rate"] >= MIN_HAND_DETECTION_RATE]

    splits = {"train": [], "val": [], "test": []}
    for r in kept:
        sid = r["signer_id"]
        if sid in TRAIN_SIGNERS:
            splits["train"].append(r)
        elif sid in VAL_SIGNERS:
            splits["val"].append(r)
        elif sid in TEST_SIGNERS:
            splits["test"].append(r)

    out = {
        "policy": {
            "train_signers": sorted(TRAIN_SIGNERS),
            "val_signers": sorted(VAL_SIGNERS),
            "test_signers": sorted(TEST_SIGNERS),
            "min_hand_detection_rate": MIN_HAND_DETECTION_RATE,
        },
        "counts": {k: len(v) for k, v in splits.items()},
        "n_dropped_low_quality": len(dropped),
        "n_classes": len({r["sign_id"] for r in kept}),
        "splits": splits,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out["counts"], indent=2))
    print(f"n_classes={out['n_classes']} n_dropped_low_quality={len(dropped)}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
