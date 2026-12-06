'use client';

import Lenis from 'lenis';

// One smooth-scroll instance for the whole page. Overlays pause it while open.
let lenis = null;
let rafId = 0;
const locks = new Set();

export const REDUCED_MOTION = '(prefers-reduced-motion: reduce)';

export function startLenis() {
  if (lenis || typeof window === 'undefined') return lenis;
  if (window.matchMedia(REDUCED_MOTION).matches) return null;

  lenis = new Lenis({ smoothWheel: true, lerp: 0.1 });
  const frame = (time) => {
    lenis?.raf(time);
    rafId = requestAnimationFrame(frame);
  };
  rafId = requestAnimationFrame(frame);
  if (locks.size) lenis.stop();
  return lenis;
}

export function destroyLenis() {
  cancelAnimationFrame(rafId);
  lenis?.destroy();
  lenis = null;
}

export const getLenis = () => lenis;

// Each overlay passes its own name, so closing one does not unlock another
export function stopScroll(owner = 'default') {
  locks.add(owner);
  lenis?.stop();
  document.documentElement.classList.add('scroll-locked');
}

export function startScroll(owner = 'default') {
  locks.delete(owner);
  if (locks.size) return;
  lenis?.start();
  document.documentElement.classList.remove('scroll-locked');
}

export function scrollToTarget(target, options = {}) {
  if (lenis) {
    // Sections carry scroll-margin-top, which Lenis honours, so they land below the fixed header
    lenis.scrollTo(target, { offset: 0, duration: 1.2, ...options });
    return;
  }
  if (typeof target === 'number') {
    window.scrollTo({ top: target, behavior: options.immediate ? 'auto' : 'smooth' });
    return;
  }
  const el = typeof target === 'string' ? document.querySelector(target) : target;
  el?.scrollIntoView({ behavior: options.immediate ? 'auto' : 'smooth' });
}
