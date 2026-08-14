import axios from 'axios'

export const API_BASE = 'http://localhost:8000'
export const WS_BASE = 'ws://localhost:8000'

export const api = axios.create({ baseURL: API_BASE })

export function audioUrl(path) {
  if (!path) return null
  return path.startsWith('http') ? path : `${API_BASE}${path}`
}
