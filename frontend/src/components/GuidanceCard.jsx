const AREAS = [
  ['monitoring', 'Monitoring'],
  ['beds', 'Beds'],
  ['staffing', 'Staffing'],
  ['supplies', 'Supplies'],
  ['coordination', 'Coordination'],
]

// Hospital preparedness guidance that matches the forecast's risk level and horizon.
export default function GuidanceCard({ guidance }) {
  return (
    <section className="card guidance-card">
      <div className="card-kicker">Hospital preparedness · {guidance.type} ({guidance.lead_time})</div>
      <div className="plan-numbers">{guidance.plan_numbers}</div>

      <dl className="actions">
        {AREAS.map(([key, label]) => (
          <div key={key} className="action-row">
            <dt>{label}</dt>
            <dd>{guidance.actions[key]}</dd>
          </div>
        ))}
      </dl>

      {guidance.watch && <div className="watch">{guidance.watch}</div>}
      <p className="disclaimer">{guidance.disclaimer}</p>
    </section>
  )
}
