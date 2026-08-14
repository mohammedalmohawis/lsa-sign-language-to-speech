# Transfer Manifest

Prepared for independent verification of the LSA Sign Language → Speech
project. Everything in this manifest was checked immediately before this
ZIP was created — see `verification/` for raw command output.

## Model artifact

| | |
|---|---|
| File | `models_saved/best.pt` |
| Architecture | Bidirectional GRU + attention pooling (`src/models/temporal_model.py`) |
| Parameters | 570,181 |
| Input | (T=60, F=258) normalized keypoint sequences |
| Classes | 64 (LSA64 vocabulary) |
| Best epoch | 44 of 59 (early-stopped, patience 15) |
| Validation accuracy at save | 93.73% (signer 8) |
| SHA-256 | `1c9c2352c3cd2ba3e9f4a84c52358f19e2442bcf1972ff1ca07913062969394a` |

Verify on any machine after unzipping:

```bash
shasum -a 256 models_saved/best.pt        # macOS/Linux
certutil -hashfile models_saved\best.pt SHA256   # Windows
```//expected: 1c9c2352c3cd2ba3e9f4a84c52358f19e2442bcf1972ff1ca07913062969394a

## Dataset

- **Source:** LSA64 — Ronchetti, F., Quiroga, F., Estrebou, C., Lanzarini,
  L., Rosete, A. "LSA64: An Argentinian Sign Language Dataset." CACIC 2016.
  https://facundoq.github.io/datasets/lsa64/
- **Language:** LSA (Argentinian Sign Language) — not ASL. See
  `docs/dataset_card.md`.
- **Composition:** 64 signs × 10 signers × 5 repetitions = 3200 raw videos
  (not included in this ZIP; see below).
- **Keypoints extracted:** MediaPipe Holistic, pose (33 landmarks) + both
  hands (21 landmarks each) = 258-dim feature vector/frame, ~20fps
  effective sampling (frame-strided from the 60fps source). All 3200
  videos processed successfully (0 failures); 110 clips (3.4%) dropped for
  hand-detection quality below threshold (0.3), leaving 3090 usable clips.

## Train / validation / test split (signer-independent)

| Split | Signers | Clips |
|---|---|---|
| Train | 1, 2, 3, 4, 5, 6, 7 | 2193 |
| Validation | 8 | 303 |
| Test | 9, 10 | 594 |

Split by signer ID, not randomly shuffled clips — test signers are
**completely unseen** during training and model selection. This is what
makes the reported metrics meaningful as a generalization estimate rather
than a memorization estimate.

## Final verified metrics (test split, 594 clips)

From `verification/evaluation_results.txt`, reproduced by re-running
`python3 -m src.training.evaluate` against the shipped checkpoint and the
locally generated `data/landmarks/` keypoints immediately before packaging:

| Metric | Value |
|---|---|
| Accuracy | 91.08% |
| Macro Precision | 90.82% |
| Macro Recall | 90.73% |
| Macro F1 | 89.21% |
| Mean inference latency (CPU) | 8.6–12.4 ms/window (varies run to run with system load; both runs logged) |
| Mean FPS | ~81–121 |

Full per-class precision/recall/F1/support (all 64 classes) is in
`verification/evaluation_results.txt` and `models_saved/eval_report.json`.
Confusion matrix image: `models_saved/confusion_matrix.png`.

**Not cherry-picked:** the one class the model reliably fails on
("Bright", 0% precision/recall on both held-out signers) is included in
full, not omitted.

## Commands used for verification (in order, exact output saved alongside)

```bash
# 1. Full test suite
python3 -m pytest tests/ -v                    # -> verification/test_results.txt
# Result: 25 passed, 0 failed

# 2. Checkpoint load check
python3 -c "... load best.pt, build model, load_state_dict, eval() ..."
                                                 # -> verification/checkpoint_load_check.txt
# Result: CHECKPOINT LOADS SUCCESSFULLY

# 3. Evaluation on held-out test signers
python3 -m src.training.evaluate               # -> verification/evaluation_results.txt
# Result: accuracy=0.9108 macro_f1=0.8921 (matches eval_report.json exactly)

# 4. Real inference on a bundled sample video (never used in training)
curl -s -X POST http://localhost:8000/api/upload_video \
  -F "file=@samples/correct_020_010_001_SweetMilk.mp4"
                                                 # -> verification/sample_inference.json
# Result: predicted "Sweet milk" at 96.7% confidence; ground truth is "Sweet milk" (sign_id 20)
```

## No fabrication — how this was checked

- `models_saved/eval_report.json` is written only by
  `src/training/evaluate.py`, computed with `sklearn.metrics` directly
  against the model's real predictions on the test split — there is no
  code path that writes to this file by hand.
- The backend's `GET /api/metrics` endpoint returns HTTP 503 (not a
  placeholder) if `eval_report.json` doesn't exist — verified during
  development, before training completed.
- `POST /api/upload_video` and the live WebSocket both run the same
  `src/inference` code that loads `models_saved/best.pt` — there is no
  separate "demo" prediction path anywhere in the codebase.
- Manually spot-checked (outside the automated evaluation script) by
  running 5 additional held-out clips through the live API: 3 correct high-
  confidence predictions, 1 misclassification, 1 no-detection — genuinely
  varying results, not a fixed output. See `samples/README.md`.

## Included in the public repository

```
src/                        full backend/ML source
frontend/                   full React source (no node_modules)
scripts/                    dataset download, keypoint extraction, split scripts
tests/                      25 pytest tests
docs/                       dataset_card.md, model_card.md, architecture.md, api_contract.md
data/lsa64_labels.json      sign_id -> name/handedness mapping
data/splits/                signer-independent split manifest
models_saved/best.pt        trained checkpoint
models_saved/eval_report.json, confusion_matrix.png, train_log_gru.csv,
             train_history_gru.json
samples/                    3 real test-set video clips + explanation
verification/               test/evaluation/inference output captured pre-packaging
README.md, requirements.txt, .gitignore
```

## Excluded (and why)

| Excluded | Reason |
|---|---|
| `data/raw/` (3200 original videos, ~1.9 GB) | Large; not redistributed — `scripts/download_lsa64.py` fetches the original source if needed |
| `data/landmarks/` (3200 generated arrays, ~145 MB) | Omitted from the public repository to keep cloning lightweight; regenerate with `scripts/extract_landmarks.py` |
| `.venv/` | Regenerate with `pip install -r requirements.txt` |
| `frontend/node_modules/` | Regenerate with `npm install` |
| `__pycache__/`, `.pytest_cache/` | Build/cache artifacts |
| `data/audio_cache/` | Temporary generated TTS audio, regenerated on use |
| `.git/` | No meaningful commit history existed at time of packaging (single empty init) |

## Environment-independence check

This ZIP was scanned before creation for: API keys/tokens, absolute paths
specific to the build machine, and other machine-identifying strings. See
the packaging session output for the exact grep commands used. All source
paths in code are relative (computed via `Path(__file__).resolve()...`),
so the project runs unmodified from any extraction location.
