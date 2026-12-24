import { RISK_STYLE } from '../format.js'

export default function RiskBadge({ level, size = 'md' }) {
  const s = RISK_STYLE[level] || RISK_STYLE.Low
  return (
    <span className={`risk-badge ${size}`} style={{ color: s.color, background: s.bg }}>
      <span className="dot" style={{ background: s.color }} />
      {level} risk
    </span>
  )
}
