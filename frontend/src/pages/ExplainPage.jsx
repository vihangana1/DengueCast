import { useEffect, useState } from 'react'
import { api } from '../api.js'
import WeekControls from '../components/WeekControls.jsx'
import InfoTip from '../components/InfoTip.jsx'
import { GROUP_COLOR, HORIZON_LABEL, featureLabel, niceDate } from '../format.js'

const SHAP_HELP =
  'SHAP splits a forecast into the push from each input. The numbers are on a log scale, so compare their sizes, not their exact values.'

// Explanations: why did the model forecast this number? (SHAP, Random Forest)
export default function ExplainPage({ meta }) {
  const weeks = meta.replay_weeks
  const [district, setDistrict] = useState(meta.districts[0])
  const [horizon, setHorizon] = useState('4w')
  const [week, setWeek] = useState(weeks.includes('2024-06-08') ? '2024-06-08' : weeks[0])
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    api.explain(district, horizon, week)
      .then((r) => !cancelled && setResult(r))
      .catch((e) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false))
    return () => { cancelled = true }
  }, [district, horizon, week])

  return (
    <div className="page">
      <div className="page-head">
        <h1>Why this forecast?</h1>
        <p className="lead">
          See which inputs pushed the Random Forest forecast up or down for the chosen week: past cases,
          rainfall, temperature and humidity, or the time of year.
        </p>
      </div>

      <WeekControls meta={meta} district={district} setDistrict={setDistrict}
        horizon={horizon} setHorizon={setHorizon} week={week} setWeek={setWeek}>
        {loading && <span className="spinner" aria-label="Loading" />}
      </WeekControls>

      {error && <div className="alert error">{error}</div>}

      {result && (
        <div className={'grid-2' + (loading ? ' dimmed' : '')}>
          <GroupCard result={result} />
          <FeatureCard result={result} />
        </div>
      )}
    </div>
  )
}

// How much of the explanation comes from each group of inputs (in %)
function GroupCard({ result }) {
  const total = Object.values(result.groups).reduce((a, b) => a + b, 0) || 1
  const rows = Object.entries(result.groups)
    .map(([g, v]) => ({ g, pct: (v / total) * 100 }))
    .sort((a, b) => b.pct - a.pct)
  const rain = rows.find((r) => r.g === 'Rainfall')

  return (
    <section className="card">
      <div className="card-kicker">
        {HORIZON_LABEL[result.horizon]} in {result.district} · from {niceDate(result.week_start)}
      </div>
      <h2>What drove this forecast</h2>
      <p className="muted small">Share of the total push, by type of input.</p>
      <div className="group-bars">
        {rows.map(({ g, pct }) => (
          <div key={g} className="group-row">
            <span className="group-name">{g}</span>
            <div className="group-track">
              <div className="group-fill" style={{ width: `${pct}%`, background: GROUP_COLOR[g] }} />
            </div>
            <span className="group-pct">{Math.round(pct)}%</span>
          </div>
        ))}
      </div>
      {rain && (
        <p className="summary-text small-summary">
          For this week, rainfall explains about <strong>{Math.round(rain.pct)}%</strong> of the forecast.
          The rest comes mostly from {rows[0].g === 'Rainfall' ? rows[1].g.toLowerCase() : rows[0].g.toLowerCase()}.
        </p>
      )}
    </section>
  )
}

// The 10 inputs with the biggest push, up (orange) or down (teal)
function FeatureCard({ result }) {
  const max = Math.max(...result.features.map((f) => Math.abs(f.shap)), 0.0001)
  return (
    <section className="card">
      <h2>Top 10 inputs <InfoTip text={SHAP_HELP} /></h2>
      <p className="muted small">
        <span className="legend-dot up" /> pushed the forecast up &nbsp; <span className="legend-dot down" /> pushed it down
      </p>
      <div className="feature-list">
        {result.features.map((f) => {
          const w = (Math.abs(f.shap) / max) * 50
          return (
            <div key={f.feature} className="feature-row">
              <div className="feature-text">
                <span>{featureLabel(f.feature)}</span>
                <span className="muted">{formatValue(f.feature, f.value)}</span>
              </div>
              <div className="shap-track">
                <div className="shap-mid" />
                <div className={'shap-fill ' + (f.shap >= 0 ? 'up' : 'down')}
                  style={{ width: `${w}%`, left: f.shap >= 0 ? '50%' : `${50 - w}%` }} />
              </div>
            </div>
          )
        })}
      </div>
      <p className="muted small">Model explained: {result.model} (trained on 2015–2022). {result.note}</p>
    </section>
  )
}

function formatValue(feature, v) {
  if (feature.startsWith('rainy_days')) return `${v.toFixed(0)} days`
  if (feature.startsWith('rain') || feature.startsWith('max_daily')) return `${v.toFixed(1)} mm`
  if (feature.startsWith('temp')) return `${v.toFixed(1)} °C`
  if (feature.startsWith('humidity')) return `${v.toFixed(0)}%`
  if (feature.startsWith('cases')) return `${Math.round(v)} cases`
  if (feature.startsWith('is_')) return v ? 'yes' : 'no'
  return v.toFixed(2)
}
