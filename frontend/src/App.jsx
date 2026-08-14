import { NavLink, Route, Routes, Navigate } from 'react-router-dom'
import LiveTranslator from './pages/LiveTranslator.jsx'
import UploadVideo from './pages/UploadVideo.jsx'
import SupportedSigns from './pages/SupportedSigns.jsx'
import ModelPerformance from './pages/ModelPerformance.jsx'
import Architecture from './pages/Architecture.jsx'

const links = [
  { to: '/live', label: 'Live Translator' },
  { to: '/upload', label: 'Upload Video' },
  { to: '/signs', label: 'Supported Signs' },
  { to: '/performance', label: 'Model Performance' },
  { to: '/architecture', label: 'How It Works' },
]

export default function App() {
  return (
    <div className="layout">
      <nav className="navbar">
        <div className="brand">
          Sign → Speech
          <small>LSA (Argentinian Sign Language) translator</small>
        </div>
        {links.map((l) => (
          <NavLink
            key={l.to}
            to={l.to}
            className={({ isActive }) => 'navlink' + (isActive ? ' active' : '')}
          >
            {l.label}
          </NavLink>
        ))}
      </nav>
      <div className="page">
        <Routes>
          <Route path="/" element={<Navigate to="/live" replace />} />
          <Route path="/live" element={<LiveTranslator />} />
          <Route path="/upload" element={<UploadVideo />} />
          <Route path="/signs" element={<SupportedSigns />} />
          <Route path="/performance" element={<ModelPerformance />} />
          <Route path="/architecture" element={<Architecture />} />
        </Routes>
      </div>
    </div>
  )
}
