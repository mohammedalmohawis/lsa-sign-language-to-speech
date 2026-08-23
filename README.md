# Sign Language → Speech (LSA, Argentinian Sign Language)

An end-to-end system that watches a person signing — through a live webcam
or an uploaded video — recognizes individual signs from a fixed vocabulary,
assembles them into a sentence, and speaks the sentence aloud.

This package includes a **pretrained checkpoint and real, reproducible
evaluation results** — you do not need to retrain anything to see it work.
Every prediction shown in the app comes from this real pipeline running on
the included checkpoint. **No hard-coded or fabricated predictions or
metrics anywhere in this project.**

## Supported language: LSA, not ASL

**This system supports LSA (Lengua de Señas Argentina / Argentinian Sign
Language) only, at the isolated-word level, for a fixed 64-word
vocabulary.** It does **not** support American Sign Language (ASL),
British Sign Language (BSL), or any other national sign language. Sign
languages are distinct natural languages with their own grammar and
lexicon — a model trained on LSA64 does not transfer to ASL fingerspelling
or vocabulary, and nothing in this project claims otherwise. See
[`docs/dataset_card.md`](docs/dataset_card.md) for the full explanation.

## What this is — and isn't

- **Is:** isolated-sign recognition (one sign at a time from a fixed
  64-word vocabulary) extended to short continuous streams using a
  documented motion-energy heuristic to find sign boundaries, then joined
  into a sentence with simple, transparent rules.
- **Is not:** unrestricted continuous sign-language translation. It cannot
  recognize signs outside the 64-word vocabulary, cannot parse LSA grammar,
  and the "sentence" it produces is a readability pass over recognized
  glosses, not a learned translation. See **Known limitations** below and
  [`docs/model_card.md`](docs/model_card.md) for the full, honest
  accounting (including the one sign class the model gets consistently
  wrong).

## Real, verified results

Evaluated on **594 clips from 2 signers held out entirely from training and
model selection** (the realistic "new user" scenario):

| Metric | Value |
|---|---|
| Accuracy | **91.1%** |
| Macro Precision | 90.8% |
| Macro Recall | 90.7% |
| Macro F1 | 89.2% |
| Mean inference latency (CPU) | 12.4 ms/window |
| Mean FPS | 80.8 |

Reproduce this yourself with the included checkpoint — see **Quick start**
below. Full per-class breakdown, confusion matrix, and the exact commands
used are in [`verification/evaluation_results.txt`](verification/evaluation_results.txt),
[`models_saved/eval_report.json`](models_saved/eval_report.json), and
[`TRANSFER_MANIFEST.md`](TRANSFER_MANIFEST.md).

## Project layout

```
src/cv/          MediaPipe hand+pose detection & keypoint extraction
src/models/      PyTorch temporal classifier architectures (GRU, Transformer)
src/training/    Dataset loading, preprocessing, train loop, evaluation
src/inference/   Loads a saved model, sliding-window + boundary detection
src/nlp/         Gloss sequence -> sentence (rule-based, documented)
src/tts/         Text -> speech (offline, via pyttsx3)
src/backend/     FastAPI app wiring everything together (REST + WebSocket)
frontend/        React app: Live Translator, Upload Video, Supported Signs,
                 Model Performance, Architecture
scripts/         download_lsa64.py, extract_landmarks.py, make_splits.py
data/            label map and signer-independent split metadata
models_saved/    trained checkpoint (best.pt) + eval_report.json +
                 confusion_matrix.png + training logs
samples/         3 real test-set video clips for a quick sanity check
verification/    test/evaluation output captured before packaging
docs/            dataset card, model card, architecture, API contract
tests/           pytest unit tests
```

See [`docs/api_contract.md`](docs/api_contract.md) for the REST/WebSocket
contract and [`docs/architecture.md`](docs/architecture.md) for how the
pipeline stages fit together.

## What's not included (and why)

- **`data/raw/`** — the original LSA64 video dataset (~1.9 GB, 3200
  videos). Not redistributed here; `scripts/download_lsa64.py` fetches it
  from the original source if you want to retrain from scratch or
  regenerate keypoints yourself.
- **`data/landmarks/`** — the generated landmark arrays (~145 MB across
  3,200 files). They are omitted from the public source repository to keep
  cloning lightweight and can be regenerated from the raw videos with
  `scripts/extract_landmarks.py`.
- **`.venv` / `node_modules`** — regenerate with the setup commands below.
- **Temporary TTS audio cache** — regenerated on first use.

Everything needed to **load the trained model and run real inference**
(the checkpoint, label map, sample videos, and every config value the model
needs) **is included.**

## Quick start (use the pretrained model, no dataset download needed)

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend && npm install && cd ..

# Terminal 1
source .venv/bin/activate
# --ws-max-size caps a single /ws/live message at 2MB (matching
# MAX_WS_FRAME_BYTES in src/backend/main.py) — without it, uvicorn's own
# default is the real limit regardless of the app-level check.
uvicorn src.backend.main:app --reload --port 8000 --ws-max-size 2097152

# Terminal 2
cd frontend && npm run dev
```

Open http://localhost:5173.

### Linux

Same as macOS. One difference: offline TTS uses `pyttsx3`'s `espeak`
driver instead of macOS's `NSSpeechSynthesizer`; install `espeak` or
`espeak-ng` first (e.g. `sudo apt install espeak-ng` on Debian/Ubuntu). No
`afconvert` step is needed on Linux — `pyttsx3` already writes a real WAV
file there.

```bash
sudo apt install espeak-ng   # or your distro's equivalent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && cd ..

# Terminal 1
source .venv/bin/activate
uvicorn src.backend.main:app --reload --port 8000 --ws-max-size 2097152

# Terminal 2
cd frontend && npm run dev
```

### Windows (PowerShell)

Offline TTS on Windows uses `pyttsx3`'s built-in SAPI5 driver — no extra
install needed, and it also writes a real WAV file directly (the
`afconvert` post-processing step in `src/tts/speak.py` is skipped
automatically on non-macOS since that binary doesn't exist there).

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd frontend
npm install
cd ..

# Terminal 1
.venv\Scripts\Activate.ps1
uvicorn src.backend.main:app --reload --port 8000 --ws-max-size 2097152

# Terminal 2 (new window)
cd frontend
npm run dev
```

Open http://localhost:5173.

**Requires Python 3.9+ and Node 20.19+ on all platforms. No GPU required —
everything runs on CPU** (the included checkpoint was trained and
evaluated entirely on a CPU laptop).

Once both servers are running, `/api/metrics` and the **Model
Performance** page immediately show the real evaluation numbers above
(read live from `models_saved/eval_report.json`) — nothing needs to be
retrained first. Try **Upload Video** with one of the clips in
[`samples/`](samples/README.md) to see genuine inference end to end.

## Reproducing evaluation yourself

Download and extract LSA64 landmarks first using the documented pipeline,
then run the deterministic evaluation against the included checkpoint:

```bash
python3 scripts/download_lsa64.py
python3 scripts/extract_landmarks.py
python3 -m src.training.evaluate
```

This overwrites `models_saved/eval_report.json` and
`models_saved/confusion_matrix.png` with a freshly computed (and
identical, since evaluation is deterministic) copy — compare against
[`verification/evaluation_results.txt`](verification/evaluation_results.txt)
to confirm they match.

## Reproducing the full pipeline from scratch (including retraining)

Only needed if you want to retrain or modify the model. Downloads the full
1.9 GB raw video dataset.

```bash
source .venv/bin/activate

# 1. Download LSA64 (Argentinian Sign Language, 64 signs x 10 signers x 5 reps)
python3 scripts/download_lsa64.py

# 2. Extract MediaPipe keypoints from every video (slow, one-time; safe to re-run/resume)
python3 scripts/extract_landmarks.py

# 3. Build the signer-independent train/val/test split
python3 scripts/make_splits.py

# 4. Train the temporal sign classifier
python3 -m src.training.train --arch gru --epochs 80 --patience 15

# 5. Evaluate on held-out signers and generate real metrics + confusion matrix
python3 -m src.training.evaluate
```

## Tests

```bash
source .venv/bin/activate
python3 -m pytest tests/ -v
```

Covers: keypoint normalization/padding, gloss-to-sentence rules, the
motion-based boundary segmenter, the temporal model's forward/backward
pass, and the backend API contract. Full output from the last run before
packaging is saved at
[`verification/test_results.txt`](verification/test_results.txt).

## Known limitations

Documented in full, with real numbers, in
[`docs/dataset_card.md`](docs/dataset_card.md) and
[`docs/model_card.md`](docs/model_card.md):

- **Fixed 64-word LSA vocabulary.** Anything outside it is misclassified
  as the nearest known sign, not rejected.
- **Only 10 signers in the training data.** Expect lower real-world
  accuracy than the 91.1% reported above on signers, lighting, and camera
  setups unlike the training distribution.
- **Isolated-sign recognition, not continuous translation.** Continuous
  streams are segmented into individual signs with a motion-energy
  heuristic (`src/inference/boundary.py`), not a learned segmentation
  model — fast or unpaused sign transitions can be merged or split
  incorrectly.
- **Rule-based sentence construction**, not a trained language model —
  raw model predictions are always shown alongside the "corrected"
  sentence, never silently replaced.
- **One sign class the model reliably gets wrong**: "Bright" (0%
  precision/recall on the held-out test signers) — see
  `docs/model_card.md` for the full per-class table, not just the
  averages.
