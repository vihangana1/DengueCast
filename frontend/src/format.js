// Small helpers shared by all pages.

export const HORIZON_LABEL = { '1w': 'Next week', '4w': 'Next 4 weeks', '12w': 'Next 12 weeks' }
export const HORIZON_WEEKS = { '1w': 1, '4w': 4, '12w': 12 }

export const RISK_ORDER = ['Low', 'Medium', 'High', 'Very High']

export const RISK_STYLE = {
  Low: { color: '#1F7A3A', bg: '#E2F3E7' },
  Medium: { color: '#A15C07', bg: '#FDF0D5' },
  High: { color: '#C2410C', bg: '#FDE5D8' },
  'Very High': { color: '#B42318', bg: '#FBE1DF' },
}

export const cases = (n) => Math.round(n).toLocaleString('en-GB')

// "2024-06-08" -> "8 Jun 2024" (parsed as a local date, so no timezone shift)
export function niceDate(iso, opts = { day: 'numeric', month: 'short', year: 'numeric' }) {
  return new Date(iso + 'T00:00:00').toLocaleDateString('en-GB', opts)
}

export const shortMonth = (iso) => niceDate(iso, { month: 'short', year: '2-digit' })

// One colour per model, used on every chart
export const MODEL_COLOR = {
  'Linear Regression': '#C2410C',
  'Random Forest': '#0E7C86',
  XGBoost: '#2563EB',
  LSTM: '#7C3AED',
}

export const signed = (n, digits = 1) => (n > 0 ? '+' : '') + n.toFixed(digits)

// Add days to a "YYYY-MM-DD" date and return the same format
export function addDays(iso, days) {
  const d = new Date(iso + 'T00:00:00Z')
  d.setUTCDate(d.getUTCDate() + days)
  return d.toISOString().slice(0, 10)
}
