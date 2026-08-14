"""
FastAPI backend — the only layer allowed to import across src/cv, src/models,
src/inference, src/nlp, src/tts (see docs/api_contract.md for the contract
and the engineering separation rationale).
"""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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

MODEL_NOT_TRAINED_MSG = (
    "No trained model found. Run scripts/extract_landmarks.py, scripts/make_splits.py, "
    "src/training/train.py, then src/training/evaluate.py to train and evaluate a real model."
)

app = FastAPI(title="Sign Language to Speech API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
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
    path = AUDIO_DIR / filename
    if ".." in filename or not path.exists():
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
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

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
    await ws.accept()
    if not CKPT_PATH.exists():
        await ws.send_json({"error": MODEL_NOT_TRAINED_MSG})
        await ws.close(code=1011, reason="model not trained")
        return

    session = TranslationSession()
    extractor = KeypointExtractor()
    try:
        while True:
            data = await ws.receive_bytes()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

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
