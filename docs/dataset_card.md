# Dataset Card — LSA64 (Argentinian Sign Language)

## Supported sign language

**This system supports Lengua de Señas Argentina (LSA) — Argentinian Sign
Language — at the isolated-word level, for a fixed 64-word vocabulary.**
It does **not** support ASL, BSL, or any other national sign language.
Sign languages are distinct natural languages with their own grammar and
lexicon; a model trained on LSA64 will not transfer to ASL fingerspelling
or vocabulary, and this project does not claim otherwise.

## Source

- Dataset: **LSA64: An Argentinian Sign Language Dataset**
- Authors: Franco Ronchetti, Facundo Quiroga, César Estrebou, Laura Lanzarini,
  Alejandro Rosete
- Published: XXII Congreso Argentino de Ciencias de la Computación (CACIC), 2016
- Homepage: https://facundoq.github.io/datasets/lsa64/
- License/usage: released by the authors for academic/research use; this
  project uses it strictly for non-commercial, educational purposes
  (portfolio / admissions project).

## Composition

- **64 signs** (isolated words/short phrases), listed with English glosses
  in [`data/lsa64_labels.json`](../data/lsa64_labels.json).
- **10 signers**, each performing **5 repetitions** per sign.
- **3200 videos total** (64 × 10 × 5), raw (untrimmed) version, ~1.9 GB,
  filename convention `{sign_id:03d}_{signer_id:03d}_{rep_id:03d}.mp4`.
- Videos are non-expert subjects, recorded with a fixed camera, uniform
  background, most signs performed with the right hand only ("R" in the
  label file) and some with both hands ("B").

## Known limitations (documented honestly, not hidden)

- **Small signer pool (10).** This limits how well the trained model
  generalizes to unseen signers, skin tones, body types, and signing
  styles/speeds. It is *not* representative of the full diversity of LSA
  signers.
- **Isolated-word recognition, not continuous/free-form LSA.** Each clip
  contains exactly one sign performed against a static background. The
  "continuous recognition" and "sentence" features in this system are built
  by (a) running the isolated-sign model over a sliding window with
  motion-based boundary detection on a live/uploaded stream, and (b) joining
  the resulting gloss sequence with a rule-based template — this is
  fundamentally different from, and much simpler than, true continuous
  sign-language translation (which requires co-articulation modeling and
  is an open research problem).
- **Fixed 64-word vocabulary.** Any sign outside this list cannot be
  recognized; the model will simply output its closest match with low
  confidence.
- **Uniform recording conditions.** Fixed background/lighting/camera angle
  in training data vs. varied conditions in live webcam use will likely
  reduce real-world accuracy versus the held-out test numbers reported in
  `docs/model_card.md` — this gap is expected and disclosed, not hidden.

## Evaluation split (signer-independent)

To measure how well the model generalizes to *new signers* (the realistic
deployment scenario), the split is done **by signer ID**, not by random
shuffling of individual clips:

- Train: signers 1–7 (70 clips/sign × 64 = up to 2240 clips)
- Validation: signer 8
- Test: signers 9–10 (held out completely from training/validation)

Exact counts (some clips may fail keypoint extraction, e.g. subject briefly
out of frame) are recorded in `data/splits/split_manifest.json` after
extraction and logged in the model card.
