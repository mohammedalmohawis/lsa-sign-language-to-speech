import { useEffect, useState } from 'react'
import { API_BASE, api } from '../api/client.js'

function pct(x) {
  return x == null ? '—' : `${(x * 100).toFixed(1)}%`
}

export default function ModelPerformance() {
  const [metrics, setMetrics] = useState(null)
  const [pending, setPending] = useState(null)
  const [sortByWorst, setSortByWorst] = useState(true)

  useEffect(() => {
    api
      .get('/api/metrics')
      .then((res) => setMetrics(res.data))
      .catch((e) => {
        if (e.response?.status === 503) setPending(e.response.data.detail)
        else setPending(e.message)
      })
  }, [])

  if (pending) {
    return (
      <div className="card">
        <h1>Model Performance</h1>
        <p className="badge warn">Not yet available</p>
        <p className="dim" style={{ marginTop: 8 }}>{pending}</p>
      </div>
    )
  }

  if (!metrics) {
    return (
      <div className="card">
        <h1>Model Performance</h1>
        <p className="dim">Loading…</p>
      </div>
    )
  }

  const perClass = [...metrics.per_class].sort((a, b) =>
    sortByWorst ? a.f1 - b.f1 : b.f1 - a.f1
  )

  return (
    <div className="stack">
      <div className="card">
        <h1>Model Performance</h1>
        <p className="dim">
          Evaluated on held-out signers {metrics.eval_split.test_signers.join(', ')} — never seen
          during training or model selection ({metrics.eval_split.n_test_clips} test clips,{' '}
          {metrics.arch} architecture, epoch {metrics.trained_epoch}).
        </p>
      </div>

      <div className="grid cols-4">
        <div className="card stat">
          <div className="value">{pct(metrics.accuracy)}</div>
          <div className="label">Accuracy</div>
        </div>
        <div className="card stat">
          <div className="value">{pct(metrics.macro_precision)}</div>
          <div className="label">Macro Precision</div>
        </div>
        <div className="card stat">
          <div className="value">{pct(metrics.macro_recall)}</div>
          <div className="label">Macro Recall</div>
        </div>
        <div className="card stat">
          <div className="value">{pct(metrics.macro_f1)}</div>
          <div className="label">Macro F1</div>
        </div>
      </div>

      <div className="grid cols-2">
        <div className="card stat">
          <div className="value">{metrics.latency_ms.mean.toFixed(1)} ms</div>
          <div className="label">Mean inference latency (CPU, per window)</div>
        </div>
        <div className="card stat">
          <div className="value">{metrics.fps_mean ? metrics.fps_mean.toFixed(1) : '—'}</div>
          <div className="label">Effective FPS</div>
        </div>
      </div>

      <div className="card">
        <h2>Confusion matrix</h2>
        <p className="small dim">Rows = true sign, columns = predicted sign.</p>
        <img
          src={`${API_BASE}/api/confusion_matrix.png`}
          alt="Confusion matrix"
          style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
        />
      </div>

      <div className="card">
        <div className="spread">
          <h2>Per-class performance</h2>
          <button className="btn secondary" onClick={() => setSortByWorst((v) => !v)}>
            {sortByWorst ? 'Showing worst first' : 'Showing best first'}
          </button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Sign</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>
            </tr>
          </thead>
          <tbody>
            {perClass.map((c) => (
              <tr key={c.sign}>
                <td>{c.sign}</td>
                <td>{pct(c.precision)}</td>
                <td>{pct(c.recall)}</td>
                <td>{pct(c.f1)}</td>
                <td className="dim">{c.support}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
