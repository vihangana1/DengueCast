import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { niceDate } from '../format.js'

const dayMonth = (iso) => niceDate(iso, { day: 'numeric', month: 'short' })

// Weekly cases before the chosen week (grey) and during the forecast period (teal).
export default function WeeksChart({ history, future }) {
  const data = [
    ...history.map((d) => ({ ...d, part: 'past' })),
    ...future.map((d) => ({ ...d, part: 'future' })),
  ]
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} margin={{ top: 10, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="#E3EAEC" vertical={false} />
        <XAxis dataKey="week_start" tickFormatter={dayMonth} minTickGap={24} tick={{ fontSize: 12, fill: '#5B6B70' }} />
        <YAxis tick={{ fontSize: 12, fill: '#5B6B70' }} width={40} />
        <Tooltip
          labelFormatter={(l) => `Week of ${niceDate(l)}`}
          formatter={(v, _n, item) => [v, item.payload.part === 'past' ? 'Cases (known)' : 'Cases (forecast period)']}
        />
        <Bar dataKey="cases" isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.week_start} fill={d.part === 'past' ? '#B8C7CB' : '#0E7C86'} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
