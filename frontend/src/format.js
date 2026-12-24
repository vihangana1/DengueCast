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

// Plain-English names for the model inputs (features)
export function featureLabel(f) {
  const lagNames = ['this week', 'last week', '2 weeks ago', '3 weeks ago']
  let m
  if ((m = f.match(/^cases_lag(\d)$/))) return `Cases ${lagNames[+m[1]]}`
  if (f === 'cases_mean_4w') return 'Average cases, last 4 weeks'
  if ((m = f.match(/^rain_lag(\d)$/))) return +m[1] === 0 ? 'Rain this week' : `Rain ${m[1]} week${+m[1] > 1 ? 's' : ''} before`
  const names = {
    rainy_days_4w: 'Rainy days, last 4 weeks',
    max_daily_rain_4w: 'Heaviest day of rain, last 4 weeks',
    temp_mean_4w: 'Average temperature, last 4 weeks',
    humidity_mean_4w: 'Average humidity, last 4 weeks',
    season_sin: 'Time of year (part 1)',
    season_cos: 'Time of year (part 2)',
  }
  if (names[f]) return names[f]
  if (f.startsWith('is_')) return `District is ${f.slice(3)}`
  return f
}

export const GROUP_COLOR = {
  'Past cases': '#1D2B30',
  Rainfall: '#0E7C86',
  'Temp + humidity': '#D99A2B',
  'Season + district': '#9AAAAE',
}
