import RiskBadge from './RiskBadge.jsx'
import InfoTip from './InfoTip.jsx'
import { HORIZON_LABEL, RISK_ORDER, cases, niceDate } from '../format.js'

const RANGE_HELP =
  'This is an 80% range. In testing (2023–2025), the real number fell inside it in about 9 out of 10 weeks.'

// The main "About X cases, likely between L and U" card.
export default function ForecastCard({ data }) {
  const higher = RISK_ORDER.indexOf(data.upper_risk_level) > RISK_ORDER.indexOf(data.risk_level)
  const others = Object.entries(data.all_models).filter(([m]) => m !== data.primary_model)

  return (
    <section className="card forecast-card">
      <div className="card-kicker">
        {HORIZON_LABEL[data.horizon]} in {data.district} · from {niceDate(data.week_start)}
      </div>

      <div className="forecast-main">
        <div>
          <div className="big-number">About {cases(data.forecast)} cases</div>
          <div className="range-text">
            Likely between <strong>{cases(data.lower)}</strong> and <strong>{cases(data.upper)}</strong>
            <InfoTip text={RANGE_HELP} />
          </div>
        </div>
        <RiskBadge level={data.risk_level} size="lg" />
      </div>

      <RangeBar lower={data.lower} forecast={data.forecast} upper={data.upper} actual={data.actual} />

      {higher && (
        <div className="upper-note">
          Upper end of the range: <RiskBadge level={data.upper_risk_level} size="sm" />
        </div>
      )}

      <div className="models-line">
        <span className="muted">Model used: {data.primary_model}.</span>{' '}
        <span className="muted">
          Other models said: {others.map(([m, v]) => `${m} ${cases(v)}`).join(' · ')}
        </span>
      </div>
    </section>
  )
}

// Horizontal bar: the shaded part is the likely range, the line is the forecast,
// and (in replay mode) a diamond shows what really happened.
function RangeBar({ lower, forecast, upper, actual }) {
  const max = Math.max(upper, actual ?? 0) * 1.15 || 1
  const pct = (v) => `${(v / max) * 100}%`
  return (
    <div className="rangebar" aria-hidden="true">
      <div className="rangebar-track">
        <div className="rangebar-band" style={{ left: pct(lower), width: `calc(${pct(upper)} - ${pct(lower)})` }} />
        <div className="rangebar-forecast" style={{ left: pct(forecast) }} />
        {actual != null && <div className="rangebar-actual" style={{ left: pct(actual) }} title="What happened" />}
      </div>
      <div className="rangebar-legend">
        <span><i className="key band" /> likely range</span>
        <span><i className="key line" /> forecast</span>
        {actual != null && <span><i className="key diamond" /> what really happened</span>}
      </div>
    </div>
  )
}
