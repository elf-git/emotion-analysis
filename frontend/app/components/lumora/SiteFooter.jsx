'use client';

import { AnimatedLink, LineReveal, Logo, PillButton } from './ui';
import { MELD_URL, REPO_URL } from './Sections';

export default function SiteFooter({ onNavigate }) {
  const columns = [
    {
      title: 'Product',
      links: [
        { label: 'Analyze a clip', screen: 'upload' },
        { label: 'Discover scenes', screen: 'discovery' },
        { label: 'Results', screen: 'dashboard' },
        { label: 'Benchmarks', screen: 'evaluation' },
      ],
    },
    {
      title: 'Resources',
      links: [
        { label: 'How it works', screen: 'how' },
        { label: 'About', screen: 'about' },
        { label: 'MELD dataset', href: MELD_URL },
      ],
    },
    {
      title: 'Social',
      links: [{ label: 'GitHub', href: REPO_URL }],
    },
  ];

  return (
    <footer className="ml-footer">
      <div className="ml-shell">
        <div className="ml-footer-cta">
          <LineReveal className="ml-footer-title" lines={['Have a scene in mind?', 'Let’s read it.']} />
          <PillButton variant="light" arrow onClick={() => onNavigate('upload')}>Start analyzing</PillButton>
        </div>

        <div className="ml-footer-cols">
          <div className="ml-footer-brand">
            <Logo light onClick={() => onNavigate('landing')} />
            <p>Explainable emotion recognition from dialogue, voice and facial expression.</p>
          </div>
          {columns.map((col) => (
            <div key={col.title} className="ml-footer-col">
              <h3>{col.title}</h3>
              <ul>
                {col.links.map((link) => (
                  <li key={link.label}>
                    {link.href ? (
                      <AnimatedLink href={link.href}>{link.label}</AnimatedLink>
                    ) : (
                      <AnimatedLink onClick={() => onNavigate(link.screen)}>{link.label}</AnimatedLink>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="ml-footer-legal">
          <span>© 2026 MoodLens</span>
          <span>An M.Sc. project in explainable multimodal emotion recognition.</span>
        </div>
      </div>
      <div className="ml-footer-watermark" aria-hidden="true">MOODLENS</div>
    </footer>
  );
}
