'use client';

import { Fragment, createContext, useContext, useEffect, useRef, useState } from 'react';

// True once the page loader has slid away. Hero reveals wait for it.
export const ReadyContext = createContext(false);
export const useReady = () => useContext(ReadyContext);

// The MoodLens mark: a lens ring with a smile inside, and a focus dot where the ring opens.
// Drawn with strokes in currentColor, so it reads at 16px and scales to a watermark.
export function LogoMark({ className = '', size, color = 'currentColor', title }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      stroke={color}
      strokeWidth="2.4"
      strokeLinecap="round"
      role={title ? 'img' : undefined}
      aria-hidden={title ? undefined : true}
      aria-label={title}
    >
      <path d="M16.27 3.24A9.75 9.75 0 1 0 21.37 9.31" />
      <path d="M8 13.4c2.2 2.9 5.8 2.9 8 0" />
      <circle cx="19.47" cy="5.73" r="1.9" fill={color} stroke="none" />
    </svg>
  );
}

export function ArrowIcon({ className = '' }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M7 17 17 7M8 7h9v9" />
    </svg>
  );
}

export function Logo({ onClick, light = false }) {
  return (
    <button type="button" className={`ml-logo ${light ? 'is-light' : ''}`} onClick={onClick} aria-label="MoodLens home">
      <LogoMark className="ml-logo-mark" color="var(--accent-1)" />
      <span>MoodLens</span>
    </button>
  );
}

export function Eyebrow({ children, className = '', dark = false }) {
  return (
    <span className={`ml-eyebrow ${dark ? 'is-dark' : ''} ${className}`}>
      <i aria-hidden="true" />
      {children}
    </span>
  );
}

export function PillButton({ children, variant = 'dark', arrow = false, className = '', ...props }) {
  return (
    <button type="button" className={`ml-pill is-${variant} ${arrow ? 'has-arrow' : ''} ${className}`} {...props}>
      <span>{children}</span>
      {arrow && (
        <span className="ml-pill-badge" aria-hidden="true">
          <ArrowIcon />
        </span>
      )}
    </button>
  );
}

export function TagChip({ children, dark = false }) {
  return <span className={`ml-chip ${dark ? 'is-dark' : ''}`}>{children}</span>;
}

export function AnimatedLink({ children, href, onClick, className = '' }) {
  if (href) {
    return (
      <a className={`ml-link ${className}`} href={href} target="_blank" rel="noreferrer">
        {children}
      </a>
    );
  }
  return (
    <button type="button" className={`ml-link ${className}`} onClick={onClick}>
      {children}
    </button>
  );
}

// Plays once when the element first enters the viewport
export function useInView(options = { threshold: 0.2 }) {
  const ref = useRef(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el || inView) return undefined;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setInView(true);
        observer.disconnect();
      }
    }, options);
    observer.observe(el);
    return () => observer.disconnect();
    // The options object is fixed for each caller
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inView]);

  return [ref, inView];
}

// Each line sits in an overflow-hidden mask and slides up into place
export function LineReveal({ lines, as: Tag = 'h2', className = '', play }) {
  const [ref, inView] = useInView({ threshold: 0.3 });
  const shown = play ?? inView;
  return (
    <Tag ref={ref} className={`ml-lines ${shown ? 'is-in' : ''} ${className}`}>
      {lines.map((line, i) => (
        <span key={i} className="ml-line-mask">
          <span className="ml-line" style={{ transitionDelay: `${i * 120}ms` }}>
            {line}
          </span>
        </span>
      ))}
    </Tag>
  );
}

// Words rise one after another. Muted words are drawn in the gray second tone.
export function WordReveal({ text, muted = '', className = '' }) {
  const [ref, inView] = useInView({ threshold: 0.25 });
  const words = text.split(' ').map((word) => ({ word, muted: false }));
  const tail = muted ? muted.split(' ').map((word) => ({ word, muted: true })) : [];
  const all = [...words, ...tail];
  return (
    <p ref={ref} className={`ml-words ${inView ? 'is-in' : ''} ${className}`}>
      {all.map((item, i) => (
        <Fragment key={i}>
          <span className="ml-word-mask">
            <span className={`ml-word ${item.muted ? 'is-muted' : ''}`} style={{ transitionDelay: `${i * 35}ms` }}>
              {item.word}
            </span>
          </span>{' '}
        </Fragment>
      ))}
    </p>
  );
}

// Fades and lifts a block in once it is on screen
export function Reveal({ children, className = '', as: Tag = 'div', delay = 0, ...rest }) {
  const [ref, inView] = useInView({ threshold: 0.15 });
  return (
    <Tag ref={ref} className={`ml-reveal ${inView ? 'is-in' : ''} ${className}`} style={{ transitionDelay: `${delay}ms` }} {...rest}>
      {children}
    </Tag>
  );
}

export function useLocalTime() {
  const [now, setNow] = useState(null);
  useEffect(() => {
    const tick = () => setNow(new Date());
    tick();
    const id = setInterval(tick, 15000);
    return () => clearInterval(id);
  }, []);
  if (!now) return { time: '', date: '' };
  const hours = now.getHours();
  const time = `${hours % 12 || 12}:${String(now.getMinutes()).padStart(2, '0')}${hours < 12 ? 'am' : 'pm'}`;
  const date = `${now.getDate()} ${now.toLocaleString('en-US', { month: 'long' })}, ${now.getFullYear()}`;
  return { time, date };
}
