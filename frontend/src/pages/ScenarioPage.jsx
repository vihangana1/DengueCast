import { useEffect, useState } from 'react'
import { api } from '../api.js'
import WeekControls from '../components/WeekControls.jsx'
import SensitivityChart from '../components/SensitivityChart.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import InfoTip from '../components/InfoTip.jsx'
import { HORIZON_LABEL, MODEL_COLOR, cases, niceDate, signed } from '../format.js'

const SENSITIVITY_HELP =
  'This shows how sensitive each model is to rainfall. It is not proof that rain causes these changes.'

// Rainfall what-if: change the rain of the 2-8 weeks before the chosen week,
// and compare how the four models react (the main research idea of DengueCast).
export default function ScenarioPage({ meta }) {
  const weeks = meta.replay_weeks
  const [district, setDistrict] = useState(meta.districts[0])
  const [horizon, setHorizon] = useState('4w')
  const [week, setWeek] = useState(weeks.includes('2024-06-08') ? '2024-06-08' : weeks[0])
  const [pct, setPct] = useState(30)

  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  // Wait until the slider stops moving for 300 ms before asking the backend
  useEffect(() => {
    let cancelled = false
    const timer = setTimeout(() => {
      setLoading(true)
      setError(null)
      api.scenario({ district, horizon, week_start: week, rain_change_pct: pct })
        .then((r) => !cancelled && setResult(r))
        .catch((e) => !cancelled && setError(e.message))
        .finally(() => !cancelled && setLoading(false))
    }, 300)
    return () => { cancelled = true; clearTimeout(timer) }
  }, [district, horizon, week, pct])

  return (
    <div className="page">
      <div className="page-head">
        <h1>What if rainfall changes?</h1>
        <p className="lead">
          Make the rain of the 2–8 weeks before the chosen week wetter or drier, and see how each of the
          four models changes its forecast. Models that are about equally accurate can react very
          differently to the same change.
        </p>
      </div>

      <WeekControls meta={meta} district={district} setDistrict={setDistrict}
        horizon={horizon} setHorizon={setHorizon} week={week} setWeek={setWeek}>
        <label className="field slider-field">
          <span className="field-label">Rainfall change: <strong className="slider-value">{signed(pct, 0)}%</strong></span>
          <input type="range" min={-50} max={50} step={5} value={pct}
            onChange={(e) => setPct(Number(e.target.value))} aria-label="Rainfall change in percent" />
          <span className="slider-scale"><span>Drier −50%</span><span>0</span><span>Wetter +50%</span></span>
        </label>
        {loading && <span className="spinner" aria-label="Loading" />}
      </WeekControls>

      {error && <div className="alert error">{error}</div>}

      {result && (
        <div className={'page' + (loading ? ' dimmed' : '')}>
          <Summary result={result} primary={meta.primary_model[horizon]} />

          <section className="card">
            <h2>
              {HORIZON_LABEL[horizon]} in {district}: actual rainfall vs {signed(pct, 0)}% rainfall
            </h2>
            <p className="muted small">Forecasts made on {niceDate(result.week_start)}, with models trained on 2015–2022.</p>
            <div className="model-grid">
              {result.models.map((m) => (
                <ModelResult key={m.model} m={m} primary={m.model === meta.primary_model[horizon]} />
              ))}
            </div>
          </section>

          <section className="card">
            <h2>How each model reacts across rainfall changes <InfoTip text={SENSITIVITY_HELP} /></h2>
            <p className="muted small">
              Each line shows how much a model's forecast moves (%) when rainfall changes from −30% to +30%.
              A flat line means the model hardly uses rainfall here.
            </p>
            <SensitivityChart curve={result.curve} models={result.models.map((m) => m.model)} selectedPct={pct} />
          </section>
        </div>
      )}
    </div>
  )
}

// One sentence that says what the result means, plus the agreement and range checks.
function Summary({ result, primary }) {
  const sorted = [...result.models].sort((a, b) => Math.abs(b.change_pct) - Math.abs(a.change_pct))
  const most = sorted[0]
  const least = sorted[sorted.length - 1]
  const p = result.rain_change_pct

  return (
    <section className="card summary-card">
      {p === 0 ? (
        <p className="summary-text">Move the slider to change the rainfall.</p>
      ) : (
        <p className="summary-text">
          With <strong>{signed(p, 0)}% rainfall</strong>, <Model name={most.model} /> changes the most
          ({signed(most.change_pct)}%) and <Model name={least.model} /> the least ({signed(least.change_pct)}%).
          The model DengueCast uses for this forecast is <Model name={primary} />.
        </p>
      )}
      <div className="chips">
        {p !== 0 && (
          <span className={'chip ' + (result.models_agree_on_direction ? 'chip-ok' : 'chip-warn')}>
            {result.models_agree_on_direction
              ? 'All four models move in the same direction'
              : 'The models disagree on the direction'}
          </span>
        )}
        {result.out_of_training_range && (
          <span className="chip chip-warn">
            Some rainfall values are higher than anything seen in training, so treat this with extra care
          </span>
        )}
      </div>
      <p className="muted small">{result.note}</p>
    </section>
  )
}

function Model({ name }) {
  return <strong style={{ color: MODEL_COLOR[name] }}>{name}</strong>
}

// One model: forecast with actual rain -> forecast with changed rain, and a bar for the change.
function ModelResult({ m, primary }) {
  const width = Math.min(Math.abs(m.change_pct), 40) / 40 * 50 // 40% change fills half the bar
  const levelChanged = m.actual_rain_level !== m.scenario_level
  return (
    <div className="model-result" style={{ borderTopColor: MODEL_COLOR[m.model] }}>
      <div className="model-name">
        {m.model} {primary && <span className="primary-tag">used for forecasts</span>}
      </div>
      <div className="model-numbers">
        <span>{cases(m.actual_rain_prediction)}</span>
        <span className="arrow">→</span>
        <strong>{cases(m.scenario_prediction)}</strong>
        <span className="muted"> cases</span>
      </div>
      <div className="change-bar" aria-hidden="true">
        <div className="change-bar-mid" />
        <div className="change-bar-fill" style={{
          background: MODEL_COLOR[m.model], width: `${width}%`,
          left: m.change_pct >= 0 ? '50%' : `${50 - width}%`,
        }} />
      </div>
      <div className="change-pct" style={{ color: MODEL_COLOR[m.model] }}>{signed(m.change_pct)}%</div>
      <div className="model-levels">
        <RiskBadge level={m.actual_rain_level} size="sm" />
        {levelChanged && <><span className="arrow">→</span><RiskBadge level={m.scenario_level} size="sm" /></>}
      </div>
    </div>
  )
}
