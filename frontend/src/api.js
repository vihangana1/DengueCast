// All calls to the FastAPI backend go through this file.
const BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(BASE + path, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    })
  } catch {
    throw new Error('Cannot reach the DengueCast backend. Is it running? (uvicorn api.main:app --reload)')
  }
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    // FastAPI sends {"detail": "..."} for our own errors, or a list for validation errors
    const detail = typeof body.detail === 'string' ? body.detail : 'The request was not valid.'
    throw new Error(detail)
  }
  return body
}

const query = (params) => '?' + new URLSearchParams(params).toString()

export const api = {
  health: () => request('/api/health'),
  meta: () => request('/api/meta'),
  replay: (district, horizon, week_start) =>
    request('/api/replay' + query({ district, horizon, week_start })),
  series: (district, horizon) => request('/api/series' + query({ district, horizon })),
  scenario: (body) => request('/api/scenario', { method: 'POST', body: JSON.stringify(body) }),
  explain: (district, horizon, week_start) =>
    request('/api/explain' + query({ district, horizon, week_start })),
  performance: () => request('/api/performance'),
  liveForecast: (body) => request('/api/live-forecast', { method: 'POST', body: JSON.stringify(body) }),
}
