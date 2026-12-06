'use client';

import { useEffect } from 'react';

// Above 1920px wide the root font size grows, so the rem grid keeps its proportions.
// Below that, the media queries in lumora.css set it.
export default function RootScale() {
  useEffect(() => {
    const apply = () => {
      const w = window.innerWidth;
      const root = document.documentElement;
      if (w <= 1920) {
        root.style.removeProperty('font-size');
        return;
      }
      const size = 16 - (16 * (((1920 - w) / 1920) * 100 * 0.6666)) / 100;
      if (size > 16) root.style.fontSize = `${size}px`;
      else root.style.removeProperty('font-size');
    };
    apply();
    window.addEventListener('resize', apply);
    return () => window.removeEventListener('resize', apply);
  }, []);

  return null;
}
