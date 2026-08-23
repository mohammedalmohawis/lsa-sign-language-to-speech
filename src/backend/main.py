"""
FastAPI backend — the only layer allowed to import across src/cv, src/models,
src/inference, src/nlp, src/tts (see docs/api_contract.md for the contract
and the engineering separation rationale).
"""
from __future__ import annotations

import json
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from src.cv.keypoints import KeypointExtractor
from src.inference.session import TranslationSession, process_full_video
from src.nlp.gloss_to_text import format_raw_prediction_log
from src.tts.speak import synthesize

ROOT = Path(__file__).resolve().parent.parent.parent
LABELS_PATH = ROOT / "data" / "lsa64_labels.json"
EVAL_REPORT_PATH = ROOT / "models_saved" / "eval_report.json"
AUDIO_DIR = ROOT / "data" / "audio_cache"
CKPT_PATH = ROOT / "models_saved" / "best.pt"

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # per-file cap enforced by upload_video's streamed read
# Global cap on any request body (applies to every endpoint, not just uploads).
# Set a bit above MAX_UPLOAD_BYTES so a multipart request carrying a file at
# exactly the file cap (plus its boundary/header/other-field overhead) still
# fits — this is a distinct, slightly looser policy from the per-file cap.
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 5 * 1024 * 1024

MODEL_NOT_TRAINED_MSG = (
    "No trained model found. Run scripts/extract_landmarks.py, scripts/make_splits.py, "
    "src/training/train.py, then src/training/evaluate.py to train and evaluate a real model."
)

# Shared by CORSMiddleware (HTTP) and ws_live's own Origin check (WebSocket
# handshakes aren't covered by CORSMiddleware or the browser's same-origin
# policy, so /ws/live has to validate Origin itself).
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# This app-level check runs after uvicorn's own WebSocket layer has already
# received and buffered the full message, so it does not by itself bound
# wire-level memory use — the real transport cap is uvicorn's --ws-max-size
# flag (see the run commands in README.md, which set it to this same value).
# Kept here too as defense-in-depth and to bound the decode/CV work below.
MAX_WS_FRAME_BYTES = 2 * 1024 * 1024  # generous headroom over a single JPEG webcam frame
MIN_WS_FRAME_INTERVAL_S = 0.05  # 20fps cap; the frontend sends at ~5.5fps (every 180ms)
# A well-behaved client should never violate the size or rate cap; repeated
# violations mean a deliberately abusive client, so disconnect rather than
# let it hold the connection open while every frame gets silently dropped.
MAX_CONSECUTIVE_WS_VIOLATIONS = 100
# Bounds decoded-image dimensions the CV/model pipeline will run on. This
# only limits post-decode processing cost, not cv2.imdecode's own peak
# allocation while decoding a maliciously crafted (but small, compressed)
# "decompression bomb" image — closing that would need parsing the image
# header for its declared dimensions before a full decode.
MAX_WS_FRAME_DIMENSION = 4096

app = FastAPI(title="Sign Language to Speech API")


@app.middleware("http")
async def reject_oversized_requests(request: Request, call_next):
    """Fast-reject requests by declared Content-Length, before Starlette
    buffers/parses the body — cheap protection against a client that's
    upfront about sending an oversized body.

    This is a pre-check only, not a substitute for real enforcement: a
    request with no Content-Length (chunked transfer-encoding) or a header
    that understates the true body size still reaches FastAPI's multipart
    parser, which fully buffers/spools the upload to disk before
    upload_video's own streamed-read cap (MAX_UPLOAD_BYTES) ever runs — so
    disk/CPU cost from a dishonest or chunked upload isn't bounded by this
    middleware or by the handler's check. Closing that gap needs enforcement
    at the ASGI receive layer or a reverse proxy in front of the app.
    """
    content_length = request.headers.get("content-length")
    if content_length is not None:
        # Content-Length is defined as ASCII decimal digits only; reject "+1",
        # "-1", whitespace-padded, non-ASCII-digit (e.g. superscripts, which
        # str.isdigit() accepts but int() rejects), or other non-numeric forms
        # rather than relying on int()'s more permissive parsing. The length
        # cap keeps this well under CPython's int-string conversion limit
        # (4300 digits, enabled by default on 3.11+ and patched 3.9/3.10) —
        # 20 digits already covers any realistic (or exabyte-absurd) body size.
        if not (
            content_length.isascii()
            and content_length.isdigit()
            and len(content_length) <= 20
        ):
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
            )
        declared_size = int(content_length)
        if declared_size > MAX_REQUEST_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "detail": f"Request body exceeds the {MAX_REQUEST_BYTES // (1024 * 1024)}MB limit."
                },
            )
    return await call_next(request)


# Added after the size-check middleware so it wraps *outside* it (Starlette
# treats the most-recently-added middleware as outermost) — this ensures the
# CORS headers are still applied to the 4xx responses the check above
# returns directly, rather than those responses bypassing CORS entirely.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/signs")
def get_signs():
    with open(LABELS_PATH) as f:
        raw = json.load(f)["labels"]
    signs = [
        {"id": int(k), "name": v["name"], "hands": v["hands"]}
        for k, v in sorted(raw.items(), key=lambda kv: int(kv[0]))
    ]
    return {
        "sign_language": "LSA (Lengua de Señas Argentina / Argentinian Sign Language)",
        "vocab_size": len(signs),
        "signs": signs,
    }


@app.get("/api/metrics")
def get_metrics():
    if not EVAL_REPORT_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model has not been trained/evaluated yet. Run src/training/train.py "
            "then src/training/evaluate.py to generate real metrics.",
        )
    with open(EVAL_REPORT_PATH) as f:
        return json.load(f)


class TTSRequest(BaseModel):
    text: str


@app.post("/api/tts")
def post_tts(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")
    path = synthesize(req.text)
    return {"audio_url": f"/api/audio/{path.name}"}


@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    if filename != Path(filename).name:
        raise HTTPException(status_code=404, detail="audio file not found")
    path = (AUDIO_DIR / filename).resolve()
    audio_dir_resolved = AUDIO_DIR.resolve()
    if not path.is_relative_to(audio_dir_resolved) or not path.is_file():
        raise HTTPException(status_code=404, detail="audio file not found")
    return FileResponse(path, media_type="audio/wav")


def _frame_to_jpeg_b64(frame: np.ndarray) -> str:
    import base64

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    if not CKPT_PATH.exists():
        raise HTTPException(status_code=503, detail=MODEL_NOT_TRAINED_MSG)

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    too_large = False
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        total = 0
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                too_large = True
                break
            tmp.write(chunk)

    if too_large:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.",
        )

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        # Match the ~20fps effective sampling rate used for training data
        # (see FRAME_STRIDE in scripts/extract_landmarks.py) regardless of
        # the uploaded video's native fps, both for train/serve consistency
        # and to keep uploads of high-fps video fast.
        stride = max(1, round(fps / 20))

        frames_vec = []
        hand_mask = []
        keyframes = []
        with KeypointExtractor() as extractor:
            idx = 0
            read_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if read_idx % stride != 0:
                    read_idx += 1
                    continue
                read_idx += 1
                kp, results = extractor.process(frame)
                frames_vec.append(kp.to_vector())
                has_hand = kp.left_hand_detected or kp.right_hand_detected
                hand_mask.append(has_hand)
                if has_hand and idx % 5 == 0 and len(keyframes) < 8:
                    annotated = extractor.draw(frame, results)
                    keyframes.append(_frame_to_jpeg_b64(annotated))
                idx += 1
        cap.release()

        if not frames_vec:
            raise HTTPException(status_code=400, detail="Could not read any frames from the uploaded video.")

        seq = np.stack(frames_vec, axis=0)
        mask = np.array(hand_mask, dtype=bool)
        session = process_full_video(seq, mask)

        raw = format_raw_prediction_log(session.raw_glosses)
        sentence = session.sentence

        audio_url = None
        if sentence:
            audio_path = synthesize(sentence)
            audio_url = f"/api/audio/{audio_path.name}"

        return {
            "raw_glosses": raw,
            "sentence": sentence,
            "audio_url": audio_url,
            "keyframes": keyframes,
            "fps_processed": fps,
            "n_frames": int(seq.shape[0]),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    # WebSocket handshakes aren't covered by CORSMiddleware or the browser's
    # same-origin policy, so any page the user has open could otherwise open
    # this socket and drive it. Reject before accept() if a browser-supplied
    # Origin doesn't match our known frontend origins. A missing Origin means
    # a non-browser client (e.g. a direct test/tool), which this check isn't
    # meant to restrict.
    origin = ws.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        await ws.close(code=1008, reason="origin not allowed")
        return

    await ws.accept()
    if not CKPT_PATH.exists():
        await ws.send_json({"error": MODEL_NOT_TRAINED_MSG})
        await ws.close(code=1011, reason="model not trained")
        return

    session = TranslationSession()
    extractor = KeypointExtractor()
    last_processed = 0.0
    consecutive_violations = 0

    async def register_violation() -> bool:
        """Count one rejected frame (oversized, too-fast, malformed, or
        oversized-after-decode) toward the sustained-abuse threshold. A
        single violation is silently dropped rather than closing the
        connection — the frontend sends well under every limit, so a
        legitimate client never notices one dropped frame — but enough
        consecutive violations means a deliberately abusive client, so that
        gets disconnected rather than left holding the connection open
        forever. Returns True if the caller should stop the loop (the
        connection has already been closed)."""
        nonlocal consecutive_violations
        consecutive_violations += 1
        if consecutive_violations > MAX_CONSECUTIVE_WS_VIOLATIONS:
            await ws.close(code=1008, reason="too many rejected frames")
            return True
        return False

    try:
        while True:
            data = await ws.receive_bytes()

            # Cheap checks before any decode/CV work: bound both the size and
            # the rate of frames this connection can force us to process, so
            # a flooding or oversized-payload client can't drive unbounded
            # CPU/memory cost.
            now = time.monotonic()
            oversized = len(data) > MAX_WS_FRAME_BYTES
            too_fast = now - last_processed < MIN_WS_FRAME_INTERVAL_S
            if oversized or too_fast:
                if await register_violation():
                    return
                continue
            last_processed = now

            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                # A malformed-but-under-size payload sent at the rate cap
                # would otherwise never trip the sustained-abuse disconnect,
                # since it never reaches the dimension check below.
                if await register_violation():
                    return
                continue
            h, w = frame.shape[:2]
            if h > MAX_WS_FRAME_DIMENSION or w > MAX_WS_FRAME_DIMENSION:
                if await register_violation():
                    return
                continue
            consecutive_violations = 0

            kp, results = extractor.process(frame)
            hand_detected = kp.left_hand_detected or kp.right_hand_detected
            event, prediction = session.process_frame(kp.to_vector(), hand_detected)

            def to_xy(points):
                return [[float(p[0]), float(p[1])] for p in points] if len(points) else []

            payload = {
                "landmarks": {
                    "pose": to_xy(kp.pose[:, :2]) if kp.pose_detected else [],
                    "left_hand": to_xy(kp.left_hand[:, :2]) if kp.left_hand_detected else [],
                    "right_hand": to_xy(kp.right_hand[:, :2]) if kp.right_hand_detected else [],
                },
                "hand_detected": hand_detected,
                "boundary_event": event,
                "current_prediction": prediction,
                "raw_sequence": session.sequence,
                "sentence": session.sentence,
            }
            await ws.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        extractor.close()


@app.get("/api/confusion_matrix.png")
def get_confusion_matrix_png():
    path = ROOT / "models_saved" / "confusion_matrix.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Confusion matrix not generated yet.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": (ROOT / "models_saved" / "best.pt").exists()}
