'use client';

import { useEffect, useRef } from 'react';

const BRUSH_RADIUS = 143;
const DECAY = 0.016;
const MAX_STEPS = 60;
const IDLE_CLEAR_FRAMES = 120;
// Warm burnt-orange glow that travels with the trail
const GLOW_RADIUS = BRUSH_RADIUS * 1.35;
const GLOW_CORE = 'rgba(207,128,71,0.55)';
const GLOW_MID = 'rgba(177,95,44,0.28)';
const GLOW_TINT = 0.32;
const GLOW_HAZE = 0.85;

const KEYWORDS = { left: 0, top: 0, center: 0.5, right: 1, bottom: 1 };

// Reads the base img's object-position (computed as e.g. "50% 0%") as 0..1 fractions
function readPosition(img) {
  const parts = getComputedStyle(img).objectPosition.split(/\s+/);
  const toFraction = (value) => {
    if (value in KEYWORDS) return KEYWORDS[value];
    if (value && value.endsWith('%')) return parseFloat(value) / 100;
    return 0.5;
  };
  return { x: toFraction(parts[0]), y: toFraction(parts[1] ?? parts[0]) };
}

// Size and offset that make an image cover a box, like object-fit: cover with that object-position
function coverRect(imgW, imgH, boxW, boxH, position) {
  const scale = Math.max(boxW / imgW, boxH / imgH);
  const w = imgW * scale;
  const h = imgH * scale;
  return { x: (boxW - w) * position.x, y: (boxH - h) * position.y, w, h };
}

/**
 * Shows the base image, and paints the revealed image wherever the pointer has just been.
 * The trail is an alpha mask that fades a little every frame.
 */
export default function LiquidReveal({ baseSrc, revealSrc, alt = '', className = '' }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const baseRef = useRef(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return undefined;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
    if (window.matchMedia('(hover: none)').matches) return undefined;

    const ctx = canvas.getContext('2d');
    const mask = document.createElement('canvas');
    const mctx = mask.getContext('2d');
    const glow = document.createElement('canvas');
    const gctx = glow.getContext('2d');
    const image = new Image();
    image.crossOrigin = 'anonymous';
    image.decoding = 'async';
    image.src = revealSrc;

    let width = 0;
    let height = 0;
    let position = { x: 0.5, y: 0.5 };
    let dpr = 1;
    let raf = 0;
    let running = false;
    let idle = 0;
    let last = null;
    const pending = [];

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      for (const c of [canvas, mask, glow]) {
        c.width = Math.round(width * dpr);
        c.height = Math.round(height * dpr);
      }
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      gctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (baseRef.current) position = readPosition(baseRef.current);
    };

    const stamp = (x, y) => {
      const g = mctx.createRadialGradient(x, y, 0, x, y, BRUSH_RADIUS);
      g.addColorStop(0, 'rgba(0,0,0,1)');
      g.addColorStop(0.55, 'rgba(0,0,0,0.82)');
      g.addColorStop(1, 'rgba(0,0,0,0)');
      mctx.fillStyle = g;
      mctx.beginPath();
      mctx.arc(x, y, BRUSH_RADIUS, 0, Math.PI * 2);
      mctx.fill();

      const h = gctx.createRadialGradient(x, y, 0, x, y, GLOW_RADIUS);
      h.addColorStop(0, GLOW_CORE);
      h.addColorStop(0.5, GLOW_MID);
      h.addColorStop(1, 'rgba(177,95,44,0)');
      gctx.fillStyle = h;
      gctx.beginPath();
      gctx.arc(x, y, GLOW_RADIUS, 0, Math.PI * 2);
      gctx.fill();
    };

    const frame = () => {
      // Fade the trail. Standing still makes it fade faster, then it is wiped.
      idle += 1;
      if (idle > IDLE_CLEAR_FRAMES) {
        mctx.clearRect(0, 0, width, height);
        gctx.clearRect(0, 0, width, height);
        ctx.clearRect(0, 0, width, height);
        running = false;
        last = null;
        return;
      }
      const fade = DECAY + Math.min(idle * 0.004, 0.5);
      for (const c of [mctx, gctx]) {
        c.globalCompositeOperation = 'destination-out';
        c.fillStyle = `rgba(0,0,0,${fade})`;
        c.fillRect(0, 0, width, height);
        c.globalCompositeOperation = 'source-over';
      }

      // Fill the gap between pointer samples so fast moves leave a solid stroke
      while (pending.length) {
        const point = pending.shift();
        if (last) {
          const dx = point.x - last.x;
          const dy = point.y - last.y;
          const dist = Math.hypot(dx, dy);
          const step = Math.max(BRUSH_RADIUS * 0.3, 1);
          const steps = Math.min(Math.ceil(dist / step), MAX_STEPS);
          for (let i = 1; i <= steps; i += 1) stamp(last.x + (dx * i) / steps, last.y + (dy * i) / steps);
        } else {
          stamp(point.x, point.y);
        }
        last = point;
      }

      ctx.clearRect(0, 0, width, height);
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(mask, 0, 0, width, height);
      if (image.complete && image.naturalWidth) {
        const r = coverRect(image.naturalWidth, image.naturalHeight, width, height, position);
        ctx.globalCompositeOperation = 'source-in';
        ctx.drawImage(image, r.x, r.y, r.w, r.h);
      }
      // Tint the revealed pixels a little, then let the glow spill past the soft edge as a haze
      ctx.globalCompositeOperation = 'source-atop';
      ctx.globalAlpha = GLOW_TINT;
      ctx.drawImage(glow, 0, 0, width, height);
      ctx.globalCompositeOperation = 'destination-over';
      ctx.globalAlpha = GLOW_HAZE;
      ctx.drawImage(glow, 0, 0, width, height);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      raf = requestAnimationFrame(frame);
    };

    const onMove = (event) => {
      const rect = wrap.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
        last = null;
        return;
      }
      pending.push({ x, y });
      idle = 0;
      if (!running) {
        running = true;
        raf = requestAnimationFrame(frame);
      }
    };

    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(wrap);
    // Layout can still move after the loader and web fonts finish, so measure again then
    let alive = true;
    document.fonts?.ready.then(() => alive && resize());
    const late = setTimeout(resize, 1600);
    window.addEventListener('load', resize);
    window.addEventListener('pointermove', onMove, { passive: true });

    return () => {
      alive = false;
      clearTimeout(late);
      window.removeEventListener('load', resize);
      cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener('pointermove', onMove);
    };
  }, [revealSrc]);

  return (
    <div ref={wrapRef} className={`ml-liquid ${className}`}>
      {/* A plain img so the canvas and the photo line up exactly */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img ref={baseRef} className="ml-liquid-base" src={baseSrc} alt={alt} fetchPriority="high" />
      <canvas ref={canvasRef} className="ml-liquid-canvas" aria-hidden="true" />
    </div>
  );
}
