import { useEffect, useRef, useState } from 'react'
import { WS_BASE, audioUrl, api } from '../api/client.js'

const SEND_INTERVAL_MS = 180

function drawLandmarks(ctx, w, h, landmarks) {
  ctx.clearRect(0, 0, w, h)
  if (!landmarks) return

  const drawPoints = (pts, color) => {
    if (!pts || pts.length === 0) return
    ctx.fillStyle = color
    for (const [x, y] of pts) {
      ctx.beginPath()
      ctx.arc(x * w, y * h, 3, 0, Math.PI * 2)
      ctx.fill()
    }
  }

  drawPoints(landmarks.pose, 'rgba(167,139,250,0.9)')
  drawPoints(landmarks.left_hand, 'rgba(74,222,128,0.95)')
  drawPoints(landmarks.right_hand, 'rgba(248,113,113,0.95)')
}

export default function LiveTranslator() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const captureCanvasRef = useRef(document.createElement('canvas'))
  const wsRef = useRef(null)
  const intervalRef = useRef(null)

  const [running, setRunning] = useState(false)
  const [status, setStatus] = useState('idle')
  const [prediction, setPrediction] = useState(null)
  const [sequence, setSequence] = useState([])
  const [sentence, setSentence] = useState('')
  const [audioUrlState, setAudioUrlState] = useState(null)
  const [error, setError] = useState(null)

  async function start() {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
      videoRef.current.srcObject = stream
      await videoRef.current.play()

      const ws = new WebSocket(`${WS_BASE}/ws/live`)
      ws.binaryType = 'arraybuffer'
      ws.onopen = () => setStatus('connected')
      ws.onclose = () => setStatus('disconnected')
      ws.onerror = () => setError('WebSocket error — is the backend running on :8000?')
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data)
        if (msg.error) {
          setError(msg.error)
          return
        }
        const canvas = canvasRef.current
        if (canvas) {
          const ctx = canvas.getContext('2d')
          drawLandmarks(ctx, canvas.width, canvas.height, msg.landmarks)
        }
        if (msg.current_prediction) setPrediction(msg.current_prediction)
        setSequence(msg.raw_sequence || [])
        setSentence(msg.sentence || '')
      }
      wsRef.current = ws

      intervalRef.current = setInterval(() => {
        if (ws.readyState !== WebSocket.OPEN) return
        const video = videoRef.current
        const cCanvas = captureCanvasRef.current
        cCanvas.width = video.videoWidth
        cCanvas.height = video.videoHeight
        const ctx = cCanvas.getContext('2d')
        ctx.drawImage(video, 0, 0)
        cCanvas.toBlob((blob) => {
          if (blob && ws.readyState === WebSocket.OPEN) blob.arrayBuffer().then((buf) => ws.send(buf))
        }, 'image/jpeg', 0.7)
      }, SEND_INTERVAL_MS)

      setRunning(true)
    } catch (e) {
      setError(e.message)
    }
  }

  function stop() {
    setRunning(false)
    setStatus('idle')
    if (intervalRef.current) clearInterval(intervalRef.current)
    if (wsRef.current) wsRef.current.close()
    const stream = videoRef.current?.srcObject
    if (stream) stream.getTracks().forEach((t) => t.stop())
  }

  async function speakSentence() {
    if (!sentence) return
    const res = await api.post('/api/tts', { text: sentence })
    setAudioUrlState(res.data.audio_url)
  }

  useEffect(() => () => stop(), [])

  return (
    <div className="stack">
      <div className="card">
        <div className="spread">
          <div>
            <h1>Live Translator</h1>
            <p className="dim">Real-time webcam signing → keypoints → recognition → speech.</p>
          </div>
          <span className={`badge ${running ? 'ok' : 'neutral'}`}>{status}</span>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          {!running ? (
            <button className="btn" onClick={start}>Start camera</button>
          ) : (
            <button className="btn secondary" onClick={stop}>Stop</button>
          )}
        </div>
        {error && <p style={{ color: 'var(--bad)', marginTop: 10 }}>{error}</p>}
      </div>

      <div className="grid cols-2">
        <div className="card">
          <div className="video-wrap">
            <video ref={videoRef} muted playsInline />
            <canvas ref={canvasRef} width={640} height={480} />
          </div>
        </div>

        <div className="stack">
          <div className="card">
            <h3>Current prediction</h3>
            {prediction ? (
              <div className="row">
                <span style={{ fontSize: 22, fontWeight: 700, color: 'var(--text-h)' }}>{prediction.sign}</span>
                <span className="badge ok">{(prediction.confidence * 100).toFixed(0)}% confidence</span>
              </div>
            ) : (
              <p className="dim small">Waiting for a recognized sign…</p>
            )}
          </div>

          <div className="card">
            <h3>Raw sign sequence</h3>
            <div className="pill-list">
              {sequence.length === 0 && <span className="dim small">—</span>}
              {sequence.map((s, i) => (
                <span key={i} className="pill">{s}</span>
              ))}
            </div>
          </div>

          <div className="card">
            <h3>Corrected sentence</h3>
            <p style={{ fontSize: 18, color: 'var(--text-h)' }}>{sentence || <span className="dim">—</span>}</p>
            <div className="row">
              <button className="btn" onClick={speakSentence} disabled={!sentence}>Speak</button>
              {audioUrlState && <audio controls autoPlay src={audioUrl(audioUrlState)} />}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
