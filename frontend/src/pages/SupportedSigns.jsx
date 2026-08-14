import { useEffect, useMemo, useState } from 'react'
import { api } from '../api/client.js'

export default function SupportedSigns() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [query, setQuery] = useState('')

  useEffect(() => {
    api
      .get('/api/signs')
      .then((res) => setData(res.data))
      .catch((e) => setError(e.message))
  }, [])

  const filtered = useMemo(() => {
    if (!data) return []
    const q = query.trim().toLowerCase()
    if (!q) return data.signs
    return data.signs.filter((s) => s.name.toLowerCase().includes(q))
  }, [data, query])

  return (
    <div className="stack">
      <div className="card">
        <h1>Supported Signs</h1>
        {data && (
          <p className="dim">
            {data.sign_language} — a fixed vocabulary of <strong>{data.vocab_size}</strong> isolated
            signs. Signs outside this list cannot be recognized.
          </p>
        )}
        {error && <p style={{ color: 'var(--bad)' }}>Failed to load: {error}</p>}
        <input
          type="search"
          placeholder="Filter signs…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ width: '100%', marginTop: 8 }}
        />
      </div>

      {data && (
        <div className="grid cols-4">
          {filtered.map((s) => (
            <div className="sign-card" key={s.id}>
              <div className="idx">#{String(s.id).padStart(2, '0')}</div>
              <div className="name">{s.name}</div>
              <div className="badge neutral" style={{ marginTop: 6 }}>
                {s.hands === 'B' ? 'both hands' : 'one hand'}
              </div>
            </div>
          ))}
          {filtered.length === 0 && <p className="dim">No signs match “{query}”.</p>}
        </div>
      )}
    </div>
  )
}
