import { useRef, useState } from 'react'
import { audioUrl, api } from '../api/client.js'

export default function UploadVideo() {
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const audioRef = useRef(null)

  async function handleSubmit(e) {
    e.preventDefault()
    if (!file) return
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await api.post('/api/upload_video', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setResult(res.data)
    } catch (err) {
      setError(err.response?.data?.detail || err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="stack">
      <div className="card">
        <h1>Upload Video</h1>
        <p className="dim">
          Upload a video of someone signing (LSA — Argentinian Sign Language). It's run through
          the real inference pipeline: keypoint extraction → boundary detection → sign
          recognition → sentence → speech. No hard-coded results.
        </p>
        <form onSubmit={handleSubmit} className="row wrap" style={{ marginTop: 12 }}>
          <input
            type="file"
            accept="video/*"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          <button className="btn" type="submit" disabled={!file || busy}>
            {busy ? 'Processing…' : 'Translate video'}
          </button>
        </form>
        {error && <p style={{ color: 'var(--bad)', marginTop: 10 }}>{error}</p>}
      </div>

      {result && (
        <>
          <div className="card">
            <h2>Result</h2>
            <div className="grid cols-2">
              <div>
                <h3>Corrected sentence</h3>
                <p style={{ fontSize: 20, color: 'var(--text-h)' }}>
                  {result.sentence || <span className="dim">No signs recognized above the confidence threshold.</span>}
                </p>
                {result.audio_url && (
                  <audio ref={audioRef} controls src={audioUrl(result.audio_url)} style={{ width: '100%' }} />
                )}
              </div>
              <div>
                <h3>Raw predictions</h3>
                {result.raw_glosses.length === 0 && <p className="dim small">None.</p>}
                <div className="pill-list">
                  {result.raw_glosses.map((g, i) => (
                    <span key={i} className="pill">
                      {g.sign} · {(g.confidence * 100).toFixed(0)}%
                    </span>
                  ))}
                </div>
              </div>
            </div>
            <p className="small dim" style={{ marginTop: 14 }}>
              Processed {result.n_frames} frames at {result.fps_processed.toFixed(1)} source FPS.
            </p>
          </div>

          {result.keyframes.length > 0 && (
            <div className="card">
              <h2>Detected keypoints (sample frames)</h2>
              <div className="grid cols-4">
                {result.keyframes.map((kf, i) => (
                  <img key={i} src={kf} alt={`keyframe ${i}`} style={{ width: '100%', borderRadius: 8 }} />
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
