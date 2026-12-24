import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { MODEL_COLOR, signed } from '../format.js'

// For each model: how much its forecast changes (%) as rainfall goes from -30% to +30%.
export default function SensitivityChart({ curve, models, selectedPct }) {
  const zero = curve.find((c) => c.rain_change_pct === 0)
  const data = curve.map((c) => {
    const row = { rain_change_pct: c.rain_change_pct }
    for (const m of models) row[m] = zero[m] > 0 ? ((c[m] - zero[m]) / zero[m]) * 100 : 0
    return row
  })
  const inView = selectedPct >= -30 && selectedPct <= 30

  return (
    <ResponsiveContainer width="100%" height={320}>
      <LineChart data={data} margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
        <CartesianGrid stroke="#E3EAEC" />
        <XAxis dataKey="rain_change_pct" tickFormatter={(v) => `${signed(v, 0)}%`}
          tick={{ fontSize: 12, fill: '#5B6B70' }}
          label={{ value: 'Change in rainfall', position: 'insideBottom', offset: -6, fontSize: 12, fill: '#5B6B70' }} />
        <YAxis tickFormatter={(v) => `${signed(v, 0)}%`} tick={{ fontSize: 12, fill: '#5B6B70' }} width={56} />
        <Tooltip formatter={(v, name) => [`${signed(v)}%`, name]} labelFormatter={(l) => `Rainfall ${signed(l, 0)}%`} />
        <Legend wrapperStyle={{ fontSize: 13, paddingTop: 12 }} />
        <ReferenceLine y={0} stroke="#9AAAAE" />
        {inView && <ReferenceLine x={selectedPct} stroke="#1D2B30" strokeDasharray="4 4" />}
        {models.map((m) => (
          <Line key={m} dataKey={m} stroke={MODEL_COLOR[m]} strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}
