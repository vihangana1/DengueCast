import { useEffect, useState } from 'react'
import { api } from '../api.js'
import Select from '../components/Select.jsx'
import ForecastCard from '../components/ForecastCard.jsx'
import GuidanceCard from '../components/GuidanceCard.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { HORIZON_LABEL, addDays, cases, niceDate } from '../format.js'

const WEEKS = 9 // the models look at the last 9 weeks

// Live forecast: the user gives the last 9 weekly case counts; the backend downloads
// the matching weather from NASA POWER and forecasts 1, 4 and 12 weeks ahead.
export default function LivePage({ meta }) {
  const lastDataWeekEnd = addDays(meta.last_data_week, 6)
  const [district, setDistrict] = useState(meta.districts[0])
  const [weekEnd, setWeekEnd] = useState(lastDataWeekEnd)
  const [recent, setRecent] = useState(Array(WEEKS).fill(''))
  const [filledFromData, setFilledFromData] = useState(false)

  const [result, setResult] = useState(null)
  const [horizon, setHorizon] = useState('4w')
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  // Pre-fill with the last 9 weeks we have in the dataset (handy for demos).
  // The user can replace them with the latest numbers from the Epidemiology Unit.
  async function fillFromData(d = district) {
    try {
      const r = await api.replay(d, '1w', meta.last_data_week)
      setRecent(r.history.slice(-WEEKS).map((w) => String(w.cases)))
      setWeekEnd(lastDataWeekEnd)
      setFilledFromData(true)
      setResult(null)
    } catch (e) {
      setError(e.message)
    }
  }

  useEffect(() => { fillFromData(district) }, [district]) // eslint-disable-line react-hooks/exhaustive-deps

  const valid = recent.every((v) => v !== '' && Number(v) >= 0 && Number.isInteger(Number(v)))

  async function runForecast(e) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const r = await api.liveForecast({ district, week_end: weekEnd, recent_cases: recent.map(Number) })
      setResult(r)
    } catch (err) {
      setResult(null)
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function setCase(i, value) {
    setRecent((old) => old.map((v, j) => (j === i ? value : v)))
    setFilledFromData(false)
  }

  // The forecast covers the weeks after week_end
  const startDate = addDays(weekEnd, 1)
  const shown = result && {
    ...result.forecasts[horizon], horizon, district: result.district, week_start: startDate,
  }

  return (
    <div className="page">
      <div className="page-head">
        <h1>Live forecast</h1>
        <p className="lead">
          Enter the dengue cases of the last 9 weeks. DengueCast downloads the matching weather from
          NASA POWER and forecasts the next week, 4 weeks and 12 weeks, using models trained on 2015–2025.
        </p>
      </div>

      <form className="card live-form" onSubmit={runForecast}>
        <div className="controls-row">
          <Select label="District" value={district} onChange={setDistrict}
            options={meta.districts.map((d) => ({ value: d, label: d }))} />
          <label className="field">
            <span className="field-label">Last week ends on</span>
            <input type="date" value={weekEnd} max={new Date().toISOString().slice(0, 10)}
              onChange={(e) => { setWeekEnd(e.target.value); setFilledFromData(false) }} required />
          </label>
          <button type="button" className="btn btn-secondary" onClick={() => fillFromData()}>
            Use the latest weeks in our data
          </button>
        </div>

        <div className="field-label cases-title">Weekly dengue cases (oldest first)</div>
        <div className="cases-grid">
          {recent.map((v, i) => (
            <label key={i} className="case-input">
              <span>to {niceDate(addDays(weekEnd, -7 * (WEEKS - 1 - i)), { day: 'numeric', month: 'short' })}</span>
              <input type="number" min="0" step="1" value={v} required
                onChange={(e) => setCase(i, e.target.value)} aria-label={`Cases in week ${i + 1}`} />
            </label>
          ))}
        </div>
        {filledFromData && (
          <p className="muted small">
            Filled with the last 9 weeks in our dataset (to {niceDate(lastDataWeekEnd)}). For a real forecast,
            enter the latest numbers from the Epidemiology Unit.
          </p>
        )}

        <div className="form-actions">
          <button type="submit" className="btn" disabled={!valid || loading}>
            {loading ? 'Getting weather from NASA…' : 'Get forecast'}
          </button>
          <span className="muted small">NASA weather can be a few days late, so very recent weeks may not work yet.</span>
        </div>
      </form>

      {error && <div className="alert error">{error}</div>}

      {result && (
        <>
          <div className="horizon-tiles">
            {Object.entries(result.forecasts).map(([h, f]) => (
              <button key={h} type="button" className={'horizon-tile' + (h === horizon ? ' selected' : '')}
                onClick={() => setHorizon(h)}>
                <span className="tile-label">{HORIZON_LABEL[h]}</span>
                <span className="tile-number">About {cases(f.forecast)}</span>
                <span className="tile-range">likely {cases(f.lower)}–{cases(f.upper)}</span>
                <RiskBadge level={f.risk_level} size="sm" />
              </button>
            ))}
          </div>

          <div className="grid-2">
            <ForecastCard data={shown} />
            <GuidanceCard guidance={shown.guidance} />
          </div>

          <section className="card">
            <h2>Data used for this forecast</h2>
            <p className="muted small">Cases as entered above; weather averaged over the district's NASA POWER points.</p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Week</th><th>Cases</th><th>Rain (mm)</th><th>Rainy days</th>
                    <th>Heaviest day (mm)</th><th>Temp (°C)</th><th>Humidity (%)</th>
                  </tr>
                </thead>
                <tbody>
                  {result.weather_used.map((w, i) => (
                    <tr key={w.week_start}>
                      <td>{niceDate(w.week_start, { day: 'numeric', month: 'short' })} – {niceDate(addDays(w.week_start, 6), { day: 'numeric', month: 'short' })}</td>
                      <td>{recent[i]}</td>
                      <td>{w.rain_mm.toFixed(1)}</td>
                      <td>{w.rainy_days}</td>
                      <td>{w.max_daily_rain_mm.toFixed(1)}</td>
                      <td>{w.temp_c.toFixed(1)}</td>
                      <td>{w.humidity_pct.toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
