import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api.js'
import { GROUP_COLOR, HORIZON_LABEL, MODEL_COLOR, signed } from '../format.js'

const BASELINE_COLOR = '#B8C7CB'
const SCENARIOS = ['-30%', '-15%', '+15%', '+30%']
const ML_MODELS = ['Linear Regression', 'Random Forest', 'XGBoost', 'LSTM']

// Performance: how well DengueCast did on 2023-2025, weeks the models never saw in training.
export default function PerformancePage({ meta }) {
  const [perf, setPerf] = useState(null)
  const [error, setError] = useState(null)
  const [horizon, setHorizon] = useState('4w')

  useEffect(() => { api.performance().then(setPerf).catch((e) => setError(e.message)) }, [])

  if (error) return <div className="alert error">{error}</div>
  if (!perf) return <div className="loading">Loading results…</div>

  const pick = (rows) => rows.filter((r) => r.horizon === horizon)
  const primary = meta.primary_model[horizon]

  return (
    <div className="page">
      <div className="page-head">
        <h1>How well does DengueCast work?</h1>
        <p className="lead">
          Results on the test period (2023–2025). The models were trained on 2015–2022 and chosen on
          2021–2022, so these weeks were never used to build or pick them.
        </p>
      </div>

      <div className="segmented" role="tablist" aria-label="Forecast horizon">
        {Object.keys(meta.horizons).map((h) => (
          <button key={h} role="tab" aria-selected={h === horizon}
            className={'seg' + (h === horizon ? ' active' : '')} onClick={() => setHorizon(h)}>
            {HORIZON_LABEL[h]}
          </button>
        ))}
      </div>

      <AccuracySection rows={pick(perf.test_scores)} primary={primary} horizon={horizon} />

      <div className="grid-2 even">
        <CoverageSection rows={pick(perf.range_coverage)} primary={primary} />
        <RiskSection rows={pick(perf.test_risk_scores)} primary={primary} />
      </div>

      <SensitivitySection rows={pick(perf.test_sensitivity)} agreement={pick(perf.test_agreement)} />

      <div className="grid-2 even">
        <ShapSection rows={perf.shap_group_shares_4w} />
        <AblationSection rows={pick(perf.ablation_validation)} />
      </div>
    </div>
  )
}

function ModelName({ name, primary }) {
  return (
    <span className="model-cell">
      <i className="model-dot" style={{ background: MODEL_COLOR[name] || BASELINE_COLOR }} />
      {name}
      {name === primary && <span className="primary-tag">used</span>}
    </span>
  )
}

// MAE bar chart + table. MAE = average size of the error, in cases.
function AccuracySection({ rows, primary, horizon }) {
  const sorted = [...rows].sort((a, b) => a.MAE - b.MAE)
  const persistence = rows.find((r) => r.model === 'Persistence baseline')
  const best = sorted[0]
  return (
    <section className="card">
      <h2>Forecast error ({HORIZON_LABEL[horizon].toLowerCase()} totals)</h2>
      <p className="muted small">
        MAE is the average size of the error in cases (lower is better). Grey bars are simple baselines:
        "repeat last week" (persistence) and "same week last year" (seasonal).
      </p>
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={sorted} layout="vertical" margin={{ top: 4, right: 50, bottom: 0, left: 10 }}>
          <CartesianGrid stroke="#E3EAEC" horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 12, fill: '#5B6B70' }} />
          <YAxis type="category" dataKey="model" width={160} tick={{ fontSize: 13, fill: '#1D2B30' }} />
          <Tooltip formatter={(v) => [v.toFixed(2), 'MAE (cases)']} />
          <Bar dataKey="MAE" isAnimationActive={false} radius={[0, 4, 4, 0]}>
            {sorted.map((r) => <Cell key={r.model} fill={MODEL_COLOR[r.model] || BASELINE_COLOR} />)}
            <LabelList dataKey="MAE" position="right" formatter={(v) => v.toFixed(1)} style={{ fontSize: 12 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>vs persistence</th></tr></thead>
          <tbody>
            {sorted.map((r) => (
              <tr key={r.model} className={r.model === best.model ? 'best-row' : ''}>
                <td><ModelName name={r.model} primary={primary} /></td>
                <td>{r.MAE.toFixed(2)}</td>
                <td>{r.RMSE.toFixed(2)}</td>
                <td>{r.R2.toFixed(2)}</td>
                <td>{signed(((persistence.MAE - r.MAE) / persistence.MAE) * 100, 0)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">"vs persistence": how much smaller the error is than repeating last week (positive is better).</p>
    </section>
  )
}

function CoverageSection({ rows, primary }) {
  return (
    <section className="card">
      <h2>Are the likely ranges honest?</h2>
      <p className="muted small">How often the real number fell inside the 80% range. The target is 80%.</p>
      <table className="data-table">
        <thead><tr><th>Model</th><th>Inside</th><th>Below</th><th>Above</th><th>Avg width</th></tr></thead>
        <tbody>
          {ML_MODELS.map((m) => rows.find((r) => r.model === m)).filter(Boolean).map((r) => (
            <tr key={r.model}>
              <td><ModelName name={r.model} primary={primary} /></td>
              <td><strong>{r.coverage_pct.toFixed(0)}%</strong></td>
              <td>{r.below_pct.toFixed(0)}%</td>
              <td>{r.above_pct.toFixed(0)}%</td>
              <td>{Math.round(r.avg_width)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

function RiskSection({ rows, primary }) {
  const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`)
  return (
    <section className="card">
      <h2>Risk levels</h2>
      <p className="muted small">
        Exact: the right level. High+ caught: real High or Very High weeks that were warned about.
        High+ correct: warnings that turned out right.
      </p>
      <table className="data-table">
        <thead><tr><th>Model</th><th>Exact</th><th>High+ caught</th><th>High+ correct</th><th>Very High</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.model}>
              <td><ModelName name={r.model} primary={primary} /></td>
              <td>{pct(r.exact_accuracy)}</td>
              <td>{pct(r.high_recall)}</td>
              <td>{pct(r.high_precision)}</td>
              <td>{r.very_high_caught}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Very High weeks were rare in 2023–2025, so that column is based on very few weeks.</p>
    </section>
  )
}

// Median % change in each model's forecast when rain changes, over all test weeks
function SensitivitySection({ rows, agreement }) {
  const get = (m, s) => rows.find((r) => r.model === m && r.scenario === s)
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.median_change_pct)), 1)
  return (
    <section className="card">
      <h2>Rainfall sensitivity across all test weeks</h2>
      <p className="muted small">
        Median change in each model's forecast when the rain of the 2–8 weeks before is changed.
        The bottom row shows how often all four models moved in the same direction.
      </p>
      <div className="table-wrap">
        <table className="data-table sens-table">
          <thead><tr><th>Model</th>{SCENARIOS.map((s) => <th key={s}>Rain {s}</th>)}</tr></thead>
          <tbody>
            {ML_MODELS.map((m) => (
              <tr key={m}>
                <td><ModelName name={m} /></td>
                {SCENARIOS.map((s) => {
                  const r = get(m, s)
                  if (!r) return <td key={s}>–</td>
                  const a = Math.min(Math.abs(r.median_change_pct) / maxAbs, 1)
                  return (
                    <td key={s} style={{ background: `rgba(${r.median_change_pct >= 0 ? '194,65,12' : '14,124,134'}, ${0.08 + a * 0.35})` }}>
                      {signed(r.median_change_pct)}%
                    </td>
                  )
                })}
              </tr>
            ))}
            <tr className="agree-row">
              <td>All 4 agree on direction</td>
              {SCENARIOS.map((s) => {
                const a = agreement.find((r) => r.scenario === s)
                return <td key={s}>{a ? `${Math.round(a.weeks_all_models_same_direction_pct)}% of weeks` : '–'}</td>
              })}
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  )
}

function ShapSection({ rows }) {
  const groups = Object.keys(GROUP_COLOR)
  return (
    <section className="card">
      <h2>What each model relies on</h2>
      <p className="muted small">Average SHAP share by type of input, 4-week forecasts (validation 2021–2022).</p>
      <div className="stack-list">
        {rows.map((r) => {
          const name = r.model || r['Unnamed: 0']
          return (
            <div key={name} className="stack-row">
              <ModelName name={name} />
              <div className="stack-bar">
                {groups.map((g) => (
                  <div key={g} style={{ width: `${r[g]}%`, background: GROUP_COLOR[g] }} title={`${g}: ${r[g]}%`} />
                ))}
              </div>
              <span className="muted small-inline">rain {Math.round(r.Rainfall)}%</span>
            </div>
          )
        })}
      </div>
      <div className="stack-legend">
        {groups.map((g) => <span key={g}><i style={{ background: GROUP_COLOR[g] }} />{g}</span>)}
      </div>
    </section>
  )
}

function AblationSection({ rows }) {
  const inputs = ['cases only', 'weather only', 'combined']
  const models = [...new Set(rows.map((r) => r.model))]
  const inputNames = [...new Set(rows.map((r) => r.inputs))]
  const order = inputs.filter((i) => inputNames.includes(i)).concat(inputNames.filter((i) => !inputs.includes(i)))
  return (
    <section className="card">
      <h2>Does weather help?</h2>
      <p className="muted small">Error (MAE) with different inputs, on validation 2021–2022. Lowest in each row is bold.</p>
      <table className="data-table">
        <thead><tr><th>Model</th>{order.map((i) => <th key={i}>{i}</th>)}</tr></thead>
        <tbody>
          {models.map((m) => {
            const vals = order.map((i) => rows.find((r) => r.model === m && r.inputs === i)?.MAE)
            const min = Math.min(...vals.filter((v) => v != null))
            return (
              <tr key={m}>
                <td><ModelName name={m} /></td>
                {vals.map((v, k) => <td key={k}>{v == null ? '–' : v === min ? <strong>{v.toFixed(1)}</strong> : v.toFixed(1)}</td>)}
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
