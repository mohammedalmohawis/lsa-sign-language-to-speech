# Model Card — LSA Temporal Sign Classifier

> **Status:** this file is populated automatically from
> `models_saved/eval_report.json` after running
> `python3 -m src.training.train` then `python3 -m src.training.evaluate`.
> The numbers below are real output from that evaluation run — nothing in
> this file is hand-typed or estimated. If you are reading this before
> training has been run, treat every number below as a placeholder to be
> regenerated.

## Task

Classify a single windowed keypoint sequence (one "sign window", produced
by the motion-based boundary detector) into one of 64 LSA (Argentinian Sign
Language) isolated signs. See [`dataset_card.md`](dataset_card.md) for the
data this was trained on.

## Architecture

Bidirectional GRU (2 layers, hidden dim 128) with learned attention pooling
over time and a 2-layer MLP classification head, OR a Transformer encoder
(3 layers, d_model 128, 4 heads) — selectable via `--arch`. See
[`../src/models/temporal_model.py`](../src/models/temporal_model.py).

Input: normalized (T=60, F=258) keypoint sequences — 33 pose landmarks
(x, y, z, visibility) + 21 left-hand + 21 right-hand landmarks (x, y, z),
centered on the shoulder midpoint and scaled by torso size.

## Training

- Optimizer: AdamW, lr 1e-3, weight decay 1e-4, cosine-free
  ReduceLROnPlateau on validation accuracy.
- Loss: cross-entropy with label smoothing 0.05.
- Augmentation: small Gaussian landmark jitter + random frame subsampling
  (mild, to avoid destroying sign meaning).
- Early stopping on validation accuracy (patience 12 epochs).
- Signer-independent split: train on signers 1–7, validate on signer 8,
  test on signers 9–10 (never seen during training or model selection).

## Evaluation results

Real output from `python3 -m src.training.evaluate`, run on the LSA64 test
split (signers 9 and 10, 594 clips total, **entirely excluded** from
training and from validation/model-selection). GRU architecture, best
checkpoint at epoch 44/59 (early-stopped, validation accuracy 93.7% on
signer 8).

| Metric | Value |
|---|---|
| Accuracy | **91.1%** |
| Macro Precision | 90.8% |
| Macro Recall | 90.7% |
| Macro F1 | 89.2% |
| Mean inference latency (CPU) | 12.4 ms/window (p50 11.0ms, p95 21.2ms) |
| Mean FPS | 80.8 |

**Per-class notes (honest, not cherry-picked):** most of the 64 signs reach
perfect or near-perfect F1 on the test signers (e.g. Catch, Help, Bathe,
Buy, Copy all 1.00). The weakest is **"Bright"** (F1 0.00 — completely
confused with another sign on both held-out signers), followed by a
handful of low-support classes (Drawer support=1, Hungry support=3, Born
support=3 — these had most of their test clips dropped by the
hand-detection-quality filter, so their per-class numbers are noisy and
not very meaningful with n<5). Full per-class table and the confusion
matrix image are in `models_saved/eval_report.json` and
`models_saved/confusion_matrix.png`, and are rendered live on the app's
**Model Performance** page — nothing here is cherry-picked or hidden.

Re-run `python3 -m src.training.evaluate` any time to regenerate this file
from the current checkpoint; the numbers above will go stale if the model
is retrained.

## Intended use & limitations

- Research/portfolio demonstration of an end-to-end CV + temporal-DL + TTS
  pipeline, not a clinical or safety-critical communication aid.
- Only recognizes the fixed 64-sign LSA vocabulary; anything else is
  misclassified as the nearest known sign with (ideally) low confidence.
- Trained on 10 signers total — expect accuracy to drop on signers, camera
  angles, lighting, and backgrounds unlike the training distribution.
- Continuous/live recognition depends on a motion-heuristic boundary
  detector, not a learned segmentation model; fast transitions between
  signs or signs performed without a "rest" pause between them can be
  merged or split incorrectly.
