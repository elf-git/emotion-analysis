'use client';

import { useEffect, useRef, useState } from 'react';
import { startScroll, stopScroll } from '../../lib/scroll';
import { SparkMark } from './ui';

const COUNT_MS = 1300;
const SLIDE_MS = 900;

const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export default function PageLoader({ onReady }) {
  const [count, setCount] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const [gone, setGone] = useState(false);
  const readyRef = useRef(onReady);

  useEffect(() => {
    readyRef.current = onReady;
  }, [onReady]);

  useEffect(() => {
    stopScroll('loader');
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let raf = 0;
    let slideTimer = 0;
    const start = performance.now();
    const duration = reduced ? 200 : COUNT_MS;

    const finish = () => {
      setLeaving(true);
      readyRef.current?.();
      startScroll('loader');
      slideTimer = setTimeout(() => setGone(true), reduced ? 0 : SLIDE_MS);
    };

    const frame = (now) => {
      const t = Math.min(1, (now - start) / duration);
      setCount(Math.round(easeInOutCubic(t) * 100));
      if (t < 1) raf = requestAnimationFrame(frame);
      else finish();
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(slideTimer);
      startScroll('loader');
    };
  }, []);

  if (gone) return null;

  return (
    <div className={`ml-loader ${leaving ? 'is-leaving' : ''}`} role="status" aria-live="polite" aria-label={`Loading ${count}%`}>
      <div className="ml-loader-inner">
        <div className="ml-loader-brand">
          <SparkMark className="ml-loader-mark" color="#cf8047" />
          <span>MoodLens</span>
        </div>
        <p className="ml-loader-tagline">Reading emotion through every signal.</p>
      </div>
      <div className="ml-loader-foot">
        <div className="ml-loader-track">
          <div className="ml-loader-fill" style={{ transform: `scaleX(${count / 100})` }} />
        </div>
        <div className="ml-loader-meta">
          <span>Loading</span>
          <span className="ml-tabular">{String(count).padStart(3, '0')}</span>
        </div>
      </div>
    </div>
  );
}
