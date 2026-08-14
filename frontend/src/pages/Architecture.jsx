const stages = [
  {
    title: 'Camera / Video input',
    body: 'Browser webcam (Live Translator) or an uploaded file (Upload Video). Live frames are captured to a canvas at ~5-10 fps and sent to the backend as JPEG over a WebSocket; uploaded files are read frame-by-frame server-side with OpenCV.',
  },
  {
    title: 'Person & hand detection + pose/hand keypoints',
    body: 'MediaPipe Holistic runs on every frame (src/cv/keypoints.py), producing 33 pose landmarks and 21 landmarks per hand (x, y, z, [visibility]). This is the same detector used for both live and uploaded video, so behavior is identical between the two modes.',
  },
  {
    title: 'Normalization (visual features)',
    body: 'Each frame is re-centered on the midpoint of the shoulders and scaled by torso size (src/training/preprocessing.py), making the features invariant to where the signer stands and how close they are to the camera.',
  },
  {
    title: 'Sign boundary detection',
    body: "A motion-energy heuristic on the hands (src/inference/boundary.py) tracks when the signer's hands are moving vs. at rest. A sustained rest period closes the current sign window, so continuous signing can be segmented into individual signs without a manual clapperboard.",
  },
  {
    title: 'Temporal sign recognition',
    body: 'Each closed window is classified by a bidirectional GRU (or Transformer, selectable at training time) with attention pooling over time (src/models/temporal_model.py), trained on LSA64 keypoint sequences. Output is a probability distribution over the 64-sign vocabulary.',
  },
  {
    title: 'Sign sequence → sentence',
    body: 'Recognized signs above a confidence threshold accumulate into a raw gloss sequence. src/nlp/gloss_to_text.py joins them into a readable sentence with simple, documented rules (not a black-box language model) — and the raw gloss predictions are always shown alongside the corrected sentence, never replaced by it.',
  },
  {
    title: 'Text → Speech',
    body: "The final sentence is synthesized to a real WAV file offline via the OS speech engine (pyttsx3 + afconvert, src/tts/speak.py) — no cloud TTS API, so it works without a network connection. Audio is cached and can be replayed from the UI.",
  },
]

export default function Architecture() {
  return (
    <div className="stack">
      <div className="card">
        <h1>Architecture / How It Works</h1>
        <p className="dim">
          End-to-end pipeline: Camera/Video → Person &amp; Hand Detection → Keypoints →
          Normalization → Boundary Detection → Temporal Sign Recognition → Gloss Sequence
          → Sentence → Text-to-Speech.
        </p>
      </div>

      <div className="card">
        <h2>Pipeline stages</h2>
        <div className="step-list">
          {stages.map((s, i) => (
            <div className="step" key={s.title}>
              <div className="num">{i + 1}</div>
              <div>
                <h3>{s.title}</h3>
                <p className="small dim">{s.body}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid cols-2">
        <div className="card">
          <h2>Engineering separation</h2>
          <table>
            <tbody>
              <tr><td className="mono">src/cv</td><td className="small dim">MediaPipe detection only</td></tr>
              <tr><td className="mono">src/models</td><td className="small dim">PyTorch model definitions</td></tr>
              <tr><td className="mono">src/training</td><td className="small dim">Dataset, train loop, evaluation</td></tr>
              <tr><td className="mono">src/inference</td><td className="small dim">Sliding window + boundary detection</td></tr>
              <tr><td className="mono">src/nlp</td><td className="small dim">Gloss → sentence</td></tr>
              <tr><td className="mono">src/tts</td><td className="small dim">Text → speech</td></tr>
              <tr><td className="mono">src/backend</td><td className="small dim">FastAPI wiring (only layer that imports the rest)</td></tr>
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>Honest limitations</h2>
          <ul className="small dim" style={{ margin: 0, paddingLeft: 18 }}>
            <li>Fixed 64-word LSA vocabulary — not free-form sign language translation.</li>
            <li>Trained on 10 signers; accuracy on new signers/lighting/backgrounds will be lower than the reported test metrics.</li>
            <li>Sign-boundary detection is a motion heuristic, not a learned segmentation model.</li>
            <li>Sentence building is rule-based, not a trained language model — it will not produce full grammatical sentences for arbitrary gloss sequences.</li>
          </ul>
          <p className="small" style={{ marginTop: 10 }}>
            See <code>docs/dataset_card.md</code> and <code>docs/model_card.md</code> for full detail.
          </p>
        </div>
      </div>
    </div>
  )
}
