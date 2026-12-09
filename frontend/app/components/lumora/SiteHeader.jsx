'use client';

import { useCallback, useEffect, useState } from 'react';
import { startScroll, stopScroll } from '../../lib/scroll';
import { Logo, PillButton, useLocalTime } from './ui';

export const HEADER_LINKS = [
  { id: 'landing', label: 'Home' },
  { id: 'discovery', label: 'Discover' },
  { id: 'upload', label: 'Analyze' },
  { id: 'dashboard', label: 'Results', needsResult: true },
  { id: 'evaluation', label: 'Benchmarks' },
  { id: 'about', label: 'About' },
];

const MENU_LINKS = [
  { id: 'landing', label: 'Home' },
  { id: 'discovery', label: 'Discover scenes' },
  { id: 'upload', label: 'Analyze a clip' },
  { id: 'dashboard', label: 'Results', needsResult: true },
  { id: 'segment', label: 'Segments', needsResult: true },
  { id: 'explainability', label: 'Explainability', needsResult: true },
  { id: 'transcript', label: 'Transcript', needsResult: true },
  { id: 'evaluation', label: 'Benchmarks' },
  { id: 'about', label: 'About' },
];

function NavMenu({ open, onClose, onNavigate, activeScreen, hasResult }) {
  const { time, date } = useLocalTime();

  useEffect(() => {
    if (!open) return undefined;
    stopScroll('menu');
    const onKey = (event) => event.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      startScroll('menu');
    };
  }, [open, onClose]);

  const go = (id) => {
    onClose();
    onNavigate(id);
  };

  return (
    <div className={`ml-menu ${open ? 'is-open' : ''}`} aria-hidden={!open} inert={!open}>
      <div className="ml-shell ml-menu-top">
        <Logo light onClick={() => go('landing')} />
        <button type="button" className="ml-menu-btn is-light" onClick={onClose}>
          Close
          <span className="ml-menu-icon is-close" aria-hidden="true"><i /><i /></span>
        </button>
      </div>

      <nav className="ml-shell ml-menu-list" aria-label="Full menu">
        {MENU_LINKS.map((link, i) => {
          const disabled = link.needsResult && !hasResult;
          const current = activeScreen === link.id;
          return (
            <button
              key={link.id}
              type="button"
              className={`ml-menu-item ${current ? 'is-current' : ''}`}
              style={{ transitionDelay: open ? `${80 + i * 45}ms` : '0ms' }}
              onClick={() => go(link.id)}
              aria-current={current ? 'page' : undefined}
            >
              <span className="ml-menu-index">{String(i + 1).padStart(2, '0')}</span>
              <span className="ml-menu-label">{link.label}</span>
              {disabled && <span className="ml-menu-note">Run an analysis first</span>}
            </button>
          );
        })}
      </nav>

      <div className="ml-shell ml-menu-bottom">
        <span className="ml-tabular">{time} · {date}</span>
        <PillButton variant="light" arrow onClick={() => go('upload')}>Start analyzing</PillButton>
      </div>
    </div>
  );
}

export default function SiteHeader({ activeScreen, onNavigate, hasResult, overHero }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const closeMenu = useCallback(() => setMenuOpen(false), []);
  const [scrolled, setScrolled] = useState(false);
  const { time, date } = useLocalTime();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const solid = !overHero || scrolled;

  return (
    <>
      <header className={`ml-header ${solid ? 'is-solid' : ''}`}>
        <div className="ml-shell ml-header-inner">
          <Logo onClick={() => onNavigate('landing')} />

          <nav className="ml-header-nav" aria-label="Main">
            {HEADER_LINKS.map((link) => {
              const current = activeScreen === link.id || (link.id === 'dashboard' && ['segment', 'explainability', 'transcript'].includes(activeScreen));
              return (
                <button
                  key={link.id}
                  type="button"
                  className={`ml-header-link ${current ? 'is-current' : ''}`}
                  aria-label={link.label}
                  title={link.needsResult && !hasResult ? 'Run an analysis first' : undefined}
                  aria-current={current ? 'page' : undefined}
                  onClick={() => onNavigate(link.id)}
                >
                  {link.label}
                </button>
              );
            })}
          </nav>

          <div className="ml-header-right">
            {time && (
              <span className="ml-time-chip ml-tabular" aria-label={`Local time ${time}, ${date}`}>
                {time}, {date}
              </span>
            )}
            <button type="button" className="ml-menu-btn" onClick={() => setMenuOpen(true)} aria-expanded={menuOpen}>
              Menu
              <span className="ml-menu-icon" aria-hidden="true"><i /><i /></span>
            </button>
          </div>
        </div>
      </header>

      <NavMenu
        open={menuOpen}
        onClose={closeMenu}
        onNavigate={onNavigate}
        activeScreen={activeScreen}
        hasResult={hasResult}
      />
    </>
  );
}
