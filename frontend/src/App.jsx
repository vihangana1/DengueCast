import { useEffect, useState } from 'react'
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { api } from './api.js'
import ReplayPage from './pages/ReplayPage.jsx'
import ScenarioPage from './pages/ScenarioPage.jsx'
import LivePage from './pages/LivePage.jsx'
import ExplainPage from './pages/ExplainPage.jsx'
import PerformancePage from './pages/PerformancePage.jsx'

const PAGES = [
  { path: '/replay', label: 'Replay' },
  { path: '/scenarios', label: 'Rainfall scenarios' },
  { path: '/live', label: 'Live forecast' },
  { path: '/explain', label: 'Explanations' },
  { path: '/performance', label: 'Performance' },
]

export default function App() {
  // meta = districts, horizons, models and the weeks that can be replayed (loaded once)
  const [meta, setMeta] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.meta().then(setMeta).catch((e) => setError(e.message))
  }, [])

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">D</span>
          <div>
            <div className="brand-name">DengueCast</div>
            <div className="brand-tag">Dengue forecasts for Galle, Matara &amp; Hambantota</div>
          </div>
        </div>
        <nav className="tabs">
          {PAGES.map((p) => (
            <NavLink key={p.path} to={p.path} className={({ isActive }) => 'tab' + (isActive ? ' active' : '')}>
              {p.label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="content">
        {error && <div className="alert error">{error}</div>}
        {!meta && !error && <div className="loading">Loading…</div>}
        {meta && (
          <Routes>
            <Route path="/" element={<Navigate to="/replay" replace />} />
            <Route path="/replay" element={<ReplayPage meta={meta} />} />
            <Route path="/scenarios" element={<ScenarioPage meta={meta} />} />
            <Route path="/live" element={<LivePage meta={meta} />} />
            <Route path="/explain" element={<ExplainPage meta={meta} />} />
            <Route path="/performance" element={<PerformancePage meta={meta} />} />
            <Route path="*" element={<Navigate to="/replay" replace />} />
          </Routes>
        )}
      </main>

      <footer className="footer">
        Indicative decision support only, not clinical advice. Final decisions rest with hospital
        administrators and public health officers.
      </footer>
    </div>
  )
}
