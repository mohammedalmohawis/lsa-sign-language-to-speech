# Architecture

## Pipeline

```
Camera / uploaded video
        │
        ▼
MediaPipe Holistic (src/cv/keypoints.py)
  pose (33 landmarks) + left/right hand (21 landmarks each)
  frames downscaled to 480px wide, ~20fps effective sampling
  (measured: MediaPipe's per-frame cost, not resolution or
  decoding, is the CPU bottleneck — see keypoints.py docstring)
        │
        ▼
Normalization (src/training/preprocessing.py)
  center on shoulder midpoint, scale by torso size
        │
        ▼
Boundary detection (src/inference/boundary.py)
  motion-energy heuristic on hand landmarks: sustained "rest"
  closes a sign window (live/continuous streams only — isolated
  training clips are used whole, see "Known gap" below)
        │
        ▼
Temporal classifier (src/models/temporal_model.py)
  BiGRU + attention pooling (default) or Transformer encoder,
  trained on LSA64 keypoint sequences (src/training/train.py)
        │
        ▼
Gloss sequence (raw model predictions, confidence-thresholded)
        │
        ▼
Sentence construction (src/nlp/gloss_to_text.py)
  rule-based joining — kept visibly separate from raw glosses,
  never silently replaces them
        │
        ▼
TTS (src/tts/speak.py)
  pyttsx3 (OS speech engine) + afconvert -> real 16-bit PCM WAV
        │
        ▼
Playback / replay in the frontend
```

## Module boundaries

Each pipeline stage lives in its own `src/` package and does not import
from unrelated stages except through `src/inference` (which composes CV +
model + boundary + nlp for serving) and `src/backend` (which is the only
layer allowed to import everything, to expose it over HTTP/WebSocket). See
[`api_contract.md`](api_contract.md) for the exact REST/WebSocket surface.

This separation is what makes the training pipeline
(`scripts/extract_landmarks.py` → `scripts/make_splits.py` →
`src/training/train.py` → `src/training/evaluate.py`) independently
runnable and testable from the serving pipeline
(`src/inference/session.py` used by `src/backend/main.py`), while sharing
the *same* normalization and (for uploaded/live video) the *same*
approximate frame-sampling rate, so there is no train/serve skew.

## Known gap: isolated-clip training vs. windowed inference

LSA64 training clips are each a single isolated sign; `SignSequenceDataset`
loads the **entire** extracted clip as one example (padded/truncated to a
fixed length), it does not run the boundary detector at training time. At
inference time on a live stream or an uploaded (potentially longer,
untrimmed) video, `src/inference/boundary.py`'s motion heuristic carves out
sub-windows to classify. These two windowing behaviors are not identical by
construction — a heuristic segmenter's window boundaries won't always match
"the whole clip" the model was trained on. In practice (verified manually
against several held-out LSA64 clips never used in training) this still
recognizes signs correctly most of the time, consistent with the ~91% held-
out test accuracy, but is a real source of error distinct from the model's
own classification accuracy, and is called out here rather than glossed
over.

## Frontend ↔ backend

The React frontend (`frontend/`) never computes a prediction itself — it
only captures camera frames or an uploaded file and renders whatever the
backend's real inference pipeline returns. The **Live Translator** page
sends JPEG frames over a WebSocket and draws returned landmark coordinates
on a `<canvas>` overlay; the **Upload Video** page POSTs a file and renders
the JSON result (raw glosses, corrected sentence, sample annotated
keyframes, and a link to the generated speech audio). **Model Performance**
reads directly from `models_saved/eval_report.json` via `GET /api/metrics`
and returns HTTP 503 with an explanatory message if that file doesn't
exist yet — it never shows placeholder numbers.
