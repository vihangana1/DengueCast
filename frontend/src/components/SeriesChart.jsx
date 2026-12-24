import {
  Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { cases, niceDate, shortMonth } from '../format.js'

// Forecast vs actual for every week of the test period, with the likely range shaded.
// Clicking on the chart picks that week.
export default function SeriesChart({ points, selectedWeek, onPickWeek }) {
  const data = points.map((p) => ({ ...p, range: [p.lower, p.upper] }))

  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart
        data={data}
        margin={{ top: 10, right: 16, bottom: 0, left: 0 }}
        onClick={(e) => e?.activeLabel && onPickWeek?.(e.activeLabel)}
        style={{ cursor: onPickWeek ? 'pointer' : 'default' }}
      >
        <CartesianGrid stroke="#E3EAEC" vertical={false} />
        <XAxis dataKey="week_start" tickFormatter={shortMonth} minTickGap={40} tick={{ fontSize: 12, fill: '#5B6B70' }} />
        <YAxis tick={{ fontSize: 12, fill: '#5B6B70' }} width={48} />
        <Tooltip content={<SeriesTooltip />} />
        <Legend wrapperStyle={{ fontSize: 13 }} />
        <Area dataKey="range" name="Likely range" fill="#0E7C86" fillOpacity={0.15} stroke="none" isAnimationActive={false} />
        <Line dataKey="actual" name="What happened" stroke="#1D2B30" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="forecast" name="Forecast" stroke="#0E7C86" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
        {selectedWeek && <ReferenceLine x={selectedWeek} stroke="#C2410C" strokeWidth={2} />}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

function SeriesTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const p = payload[0].payload
  return (
    <div className="chart-tip">
      <div className="chart-tip-title">From {niceDate(label)}</div>
      <div>Forecast: <strong>{cases(p.forecast)}</strong> ({cases(p.lower)}–{cases(p.upper)})</div>
      <div>What happened: <strong>{p.actual == null ? 'n/a' : cases(p.actual)}</strong></div>
    </div>
  )
}
