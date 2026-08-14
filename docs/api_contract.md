# Backend API Contract

Base URL (dev): `http://localhost:8000`

## REST endpoints

### `GET /api/signs`
Returns the supported vocabulary (from the trained model's label map).
```json
{
  "sign_language": "LSA (Lengua de Señas Argentina / Argentinian Sign Language)",
  "vocab_size": 64,
  "signs": [{"id": 1, "name": "Opaque", "hands": "R"}, ...]
}
```

### `GET /api/metrics`
Returns real evaluation metrics produced by `src/training/evaluate.py`, loaded
from `models_saved/eval_report.json`. No fabricated numbers — if the file is
missing, returns 503 with an explanatory message rather than fake data.
```json
{
  "eval_split": {"test_signers": [9, 10], "n_test_clips": 620},
  "accuracy": 0.0,
  "macro_precision": 0.0,
  "macro_recall": 0.0,
  "macro_f1": 0.0,
  "per_class": [{"sign": "Opaque", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}],
  "confusion_matrix": {"labels": ["Opaque", "..."], "matrix": [[0]]},
  "latency_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0},
  "fps_mean": 0.0,
  "trained_at": "iso-8601 timestamp"
}
```

### `POST /api/upload_video` (multipart/form-data, field `file`)
Runs the full offline pipeline on an uploaded video: keypoint extraction ->
sliding-window inference + boundary detection -> gloss sequence -> sentence
-> TTS.
```json
{
  "raw_glosses": [{"sign": "Water", "confidence": 0.87, "start_frame": 12, "end_frame": 40}],
  "sentence": "Water.",
  "audio_url": "/api/audio/<id>.wav",
  "keyframes": ["data:image/jpeg;base64,...", "..."],
  "fps_processed": 24.1
}
```

### `POST /api/tts` `{"text": "..."}`
Generates (or reuses cached) speech audio for arbitrary text.
```json
{"audio_url": "/api/audio/<id>.wav"}
```

### `GET /api/audio/{filename}`
Serves a generated `.wav` file for playback/replay.

## WebSocket: `GET /ws/live`

Client connects, then sends a stream of binary JPEG frames captured from the
webcam (~5-10 fps). For each frame the server responds with a JSON text
message:

```json
{
  "landmarks": {
    "pose": [[x, y], ...33],
    "left_hand": [[x, y], ...21],
    "right_hand": [[x, y], ...21]
  },
  "hand_detected": true,
  "motion_energy": 0.031,
  "boundary_event": "start" ,
  "current_prediction": {"sign": "Water", "confidence": 0.74},
  "raw_sequence": ["Water", "Food"],
  "sentence": "Water. Food."
}
```

`landmarks` coordinates are normalized `[0,1]` image-space, drawn client-side
on a `<canvas>` overlay (no image round-trip, keeps bandwidth low and
latency real-time). `current_prediction` is `null` when the model's
confidence is below the display threshold or a sign window is still filling.
`boundary_event` is one of `null | "start" | "end"`, emitted by the
motion-based segmentation module in `src/inference/boundary.py`.

## Design separation

- `src/cv` — MediaPipe detection/keypoints only, no model code.
- `src/models` — PyTorch model definitions only.
- `src/training` — dataset loading, train loop, evaluation, all persisted metrics.
- `src/inference` — loads saved model + label map, sliding-window + boundary
  detection, no HTTP code.
- `src/nlp` — gloss sequence -> sentence, no model/CV code.
- `src/tts` — text -> wav, no HTTP code.
- `src/backend` — FastAPI app wiring the above together, this is the only
  layer allowed to import from all others.
