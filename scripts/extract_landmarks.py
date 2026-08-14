"""
Stage: Video -> Hand/Pose Keypoints (dataset extraction, not live inference).

Walks data/raw/videos/**/*.mp4 (LSA64 raw videos, filenames
`{sign_id:03d}_{signer_id:03d}_{rep_id:03d}.mp4`), runs MediaPipe Holistic
over every retained frame via src/cv/keypoints.py, and writes one .npy
keypoint sequence per video into data/landmarks/, plus a manifest CSV
recording sign/signer/rep/frame-count/detection-rate for QA and later
splitting.

Parallelized across worker processes (CPU-bound: MediaPipe costs ~40ms per
frame regardless of resolution, measured directly — video decoding is not
the bottleneck). Each worker owns one MediaPipe Holistic instance for its
whole shard of videos to avoid paying model-load cost per video.

This is the slow, one-time preprocessing step (Dataset -> Preprocessing)
described in docs/dataset_card.md. Safe to interrupt and re-run: already
extracted files are skipped.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FNAME_RE = re.compile(r"^(\d{3})_(\d{3})_(\d{3})\.mp4$")

# LSA64 source is 60fps; isolated hand signs don't need that density and
# MediaPipe's per-frame cost is the real bottleneck (see keypoints.py).
# Keeping every 3rd frame (~20fps) cuts extraction time ~3x with negligible
# loss of information for this task. Used consistently at inference time too.
FRAME_STRIDE = 3

_worker_extractor = None  # one MediaPipe Holistic instance per worker process


def _init_worker():
    global _worker_extractor
    from src.cv.keypoints import KeypointExtractor

    _worker_extractor = KeypointExtractor()


def _process_one(args: tuple[str, str, int, int, int]) -> dict:
    video_path, out_npy_path, sign_id, signer_id, rep_id = args
    from src.cv.keypoints import extract_video_sequence
    import numpy as np

    try:
        seq, meta = extract_video_sequence(
            video_path, extractor=_worker_extractor, frame_stride=FRAME_STRIDE
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "video": Path(video_path).name, "error": str(e)}

    if seq.shape[0] == 0:
        return {"ok": False, "video": Path(video_path).name, "error": "0 frames read"}

    np.save(out_npy_path, seq)
    return {
        "ok": True,
        "video": Path(video_path).name,
        "npy": Path(out_npy_path).name,
        "sign_id": sign_id,
        "signer_id": signer_id,
        "rep_id": rep_id,
        "n_frames": meta["n_frames"],
        "n_frames_with_hand": meta["n_frames_with_hand"],
        "hand_detection_rate": (
            meta["n_frames_with_hand"] / meta["n_frames"] if meta["n_frames"] else 0.0
        ),
        "fps": meta["fps"],
        "effective_fps": meta["effective_fps"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", default=str(ROOT / "data" / "raw" / "videos"))
    parser.add_argument("--out_dir", default=str(ROOT / "data" / "landmarks"))
    parser.add_argument("--limit", type=int, default=None, help="process only N videos (debug)")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 1))
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(videos_dir.rglob("*.mp4"))
    if args.limit:
        video_paths = video_paths[: args.limit]
    if not video_paths:
        print(f"No .mp4 files found under {videos_dir}", file=sys.stderr)
        sys.exit(1)

    manifest_path = out_dir / "manifest.jsonl"
    existing = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            for line in f:
                try:
                    existing.add(json.loads(line)["video"])
                except Exception:
                    pass

    jobs = []
    for vp in video_paths:
        m = FNAME_RE.match(vp.name)
        if not m:
            print(f"WARNING: unexpected filename, skipping: {vp.name}", file=sys.stderr)
            continue
        if vp.name in existing:
            continue
        sign_id, signer_id, rep_id = (int(g) for g in m.groups())
        out_npy = out_dir / f"{vp.stem}.npy"
        jobs.append((str(vp), str(out_npy), sign_id, signer_id, rep_id))

    n_skipped = len(video_paths) - len(jobs)
    print(f"{len(jobs)} videos to process, {n_skipped} already done, workers={args.workers}, frame_stride={FRAME_STRIDE}")

    n_ok, n_failed = 0, 0
    t0 = time.time()
    with open(manifest_path, "a") as manifest, mp.Pool(
        processes=args.workers, initializer=_init_worker
    ) as pool:
        for result in tqdm(pool.imap_unordered(_process_one, jobs, chunksize=4), total=len(jobs)):
            if result["ok"]:
                manifest.write(json.dumps({k: v for k, v in result.items() if k != "ok"}) + "\n")
                manifest.flush()
                n_ok += 1
            else:
                print(f"FAILED {result['video']}: {result['error']}", file=sys.stderr)
                n_failed += 1

    dt = time.time() - t0
    print(f"Done in {dt/60:.1f} min. ok={n_ok} failed={n_failed} skipped(existing)={n_skipped}")


if __name__ == "__main__":
    main()
