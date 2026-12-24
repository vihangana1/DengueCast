import { useEffect, useState } from 'react'
import { api } from '../api.js'
import Select from '../components/Select.jsx'
import ForecastCard from '../components/ForecastCard.jsx'
import GuidanceCard from '../components/GuidanceCard.jsx'
import SeriesChart from '../components/SeriesChart.jsx'
import WeeksChart from '../components/WeeksChart.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { HORIZON_LABEL, HORIZON_WEEKS, cases, niceDate } from '../format.js'

// Replay: forecast a week from the test period (2023-2025) as if it were that week,
// then show what really happened. These weeks were never used for training.
export default function ReplayPage({ meta }) {
  const weeks = meta.replay_weeks
  const [district, setDistrict] = useState(meta.districts[0])
  const [horizon, setHorizon] = useState('4w')
  const [week, setWeek] = useState(weeks.includes('2024-06-08') ? '2024-06-08' : weeks[0])

  const [series, setSeries] = useState(null)
  const [replay, setReplay] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  // The chart (whole test period) only changes when district or horizon changes
  useEffect(() => {
    setSeries(null)
    api.series(district, horizon).then(setSeries).catch((e) => setError(e.message))
  }, [district, horizon])

  // The forecast changes whenever any choice changes
  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    api.replay(district, horizon, week)
      .then((r) => !cancelled && setReplay(r))
      .catch((e) => !cancelled && (setReplay(null), setError(e.message)))
      .finally(() => !cancelled && setLoading(false))
    return () => { cancelled = true }
  }, [district, horizon, week])

  return (
    <div className="page">
      <div className="page-head">
        <h1>Replay a past week</h1>
        <p className="lead">
          Pick a week from the test period (2023–2025). DengueCast forecasts as if it were that week,
          then shows what really happened. The models never saw these weeks during training.
        </p>
      </div>

      <div className="controls card">
        <Select label="District" value={district} onChange={setDistrict}
          options={meta.districts.map((d) => ({ value: d, label: d }))} />
        <Select label="Forecast for" value={horizon} onChange={setHorizon}
          options={Object.keys(meta.horizons).map((h) => ({ value: h, label: HORIZON_LABEL[h] }))} />
        <Select label="Starting from the week of" value={week} onChange={setWeek}
          options={weeks.map((w) => ({ value: w, label: niceDate(w) }))} />
        {loading && <span className="spinner" aria-label="Loading" />}
      </div>

      {error && <div className="alert error">{error}</div>}

      {replay && (
        <div className={'grid-2' + (loading ? ' dimmed' : '')}>
          <div className="stack">
            <ForecastCard data={replay} />
            <OutcomeCard data={replay} />
          </div>
          <GuidanceCard guidance={replay.guidance} />
        </div>
      )}

      {replay && (
        <section className="card">
          <h2>Weekly cases around this week</h2>
          <p className="muted small">
            Grey: weeks already known on {niceDate(replay.week_start)}. Teal: the {HORIZON_WEEKS[horizon]} week
            {HORIZON_WEEKS[horizon] > 1 ? 's' : ''} being forecast.
          </p>
          <WeeksChart history={replay.history} future={replay.future_actual} />
        </section>
      )}

      <section className="card">
        <h2>{HORIZON_LABEL[horizon]} totals across the whole test period</h2>
        <p className="muted small">
          Dashed line: forecast. Dark line: what happened. Shaded: likely range. Click the chart to pick a week.
        </p>
        {series ? (
          <SeriesChart points={series.points} selectedWeek={week} onPickWeek={setWeek} />
        ) : (
          <div className="loading">Loading chart…</div>
        )}
      </section>
    </div>
  )
}

// "What really happened": only possible in replay, because the future is already known.
function OutcomeCard({ data }) {
  const n = HORIZON_WEEKS[data.horizon]
  if (data.actual == null) {
    return (
      <section className="card outcome-card">
        <div className="card-kicker">What really happened</div>
        <p className="muted">
          Not known yet: the data ends in December 2025, before this {n}-week period finished.
          Pick an earlier week to compare with reality.
        </p>
      </section>
    )
  }
  const inside = data.actual >= data.lower && data.actual <= data.upper
  return (
    <section className="card outcome-card">
      <div className="card-kicker">What really happened</div>
      <div className="outcome-main">
        <div className="big-number small">{cases(data.actual)} cases</div>
        <RiskBadge level={data.actual_risk_level} />
      </div>
      <p className={'verdict ' + (inside ? 'ok' : 'miss')}>
        {inside ? '✓ Inside the likely range.' : '✗ Outside the likely range.'}
      </p>
      <p className="muted small">
        A simple guess ({n === 1 ? "last week's cases" : `last week's cases × ${n}`}) would have said{' '}
        <strong>{cases(data.persistence_baseline)}</strong>. The forecast said <strong>{cases(data.forecast)}</strong>.
      </p>
    </section>
  )
}
