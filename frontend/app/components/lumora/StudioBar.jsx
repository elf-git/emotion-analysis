'use client';

import { emotionColor } from '../EmotionUI';

const TABS = [
  { id: 'discovery', label: 'Discover' },
  { id: 'upload', label: 'Analyze' },
  { id: 'dashboard', label: 'Results', needsResult: true },
  { id: 'segment', label: 'Segments', needsResult: true },
  { id: 'explainability', label: 'Explainability', needsResult: true },
  { id: 'transcript', label: 'Transcript', needsResult: true },
  { id: 'evaluation', label: 'Benchmarks' },
];

function statusFor(apiHealth) {
  if (apiHealth.status !== 'healthy') return { label: 'Connecting', tone: 'warn' };
  if (!apiHealth.models_loaded) return { label: 'Models missing', tone: 'bad' };
  return { label: 'Models ready', tone: 'good' };
}

// Tab strip shown above every tool screen so each one is one click away
export default function StudioBar({ activeScreen, onNavigate, apiHealth, resultEmotion }) {
  const status = statusFor(apiHealth);
  return (
    <div className="ml-studio-bar">
      <nav className="ml-studio-tabs" aria-label="Tools">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`ml-studio-tab ${activeScreen === tab.id ? 'is-active' : ''}`}
            aria-label={tab.label}
            title={tab.needsResult && !resultEmotion ? 'Run an analysis first' : undefined}
            aria-current={activeScreen === tab.id ? 'page' : undefined}
            onClick={() => onNavigate(tab.id)}
          >
            {tab.label}
            {tab.id === 'dashboard' && resultEmotion && (
              <span className="nav-result-dot" style={{ background: emotionColor(resultEmotion) }} aria-hidden="true" />
            )}
          </button>
        ))}
      </nav>
      <span className={`ml-status is-${status.tone}`} role="status"><i aria-hidden="true" />{status.label}</span>
    </div>
  );
}
