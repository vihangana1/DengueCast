import Select from './Select.jsx'
import { HORIZON_LABEL, niceDate } from '../format.js'

// District + horizon + week pickers, shared by the Replay, Scenario and Explain pages.
export default function WeekControls({ meta, district, setDistrict, horizon, setHorizon, week, setWeek, children }) {
  return (
    <div className="controls card">
      <Select label="District" value={district} onChange={setDistrict}
        options={meta.districts.map((d) => ({ value: d, label: d }))} />
      <Select label="Forecast for" value={horizon} onChange={setHorizon}
        options={Object.keys(meta.horizons).map((h) => ({ value: h, label: HORIZON_LABEL[h] }))} />
      <Select label="Starting from the week of" value={week} onChange={setWeek}
        options={meta.replay_weeks.map((w) => ({ value: w, label: niceDate(w) }))} />
      {children}
    </div>
  )
}
