'use client';

import { useEffect, useState } from 'react';
import { scrollToTarget } from '../../lib/scroll';
import LiquidReveal from './LiquidReveal';
import { Eyebrow, LineReveal, PillButton, useReady } from './ui';

// Same person, same pose: neutral on top, the smile shows where the pointer passes.
// Photos by Pavel Danilyuk on Pexels, see public/hero/CREDITS.md.
const HERO_BASE = '/hero/neutral.jpg';
const HERO_REVEAL = '/hero/joy.jpg';

const MODALITIES = [
  {
    key: 'Text',
    title: 'What was said',
    body: 'Whisper transcribes the dialogue in English, Hindi, Malayalam or Tamil, and a DistilRoBERTa model scores each line across seven emotions.',
  },
  {
    key: 'Audio',
    title: 'How it was said',
    body: 'wav2vec 2.0 listens to the voice itself. Pitch and energy are measured per segment, so a calm line said in a raised voice is not missed.',
  },
  {
    key: 'Video',
    title: 'What the face showed',
    body: 'OpenCV finds the face in sampled frames and a Vision Transformer reads its expression, with a Grad-CAM map of where it looked.',
  },
];

const POWERED_BY = ['DistilRoBERTa', 'ViT', 'wav2vec 2.0', 'Whisper', 'OpenCV', 'Grad-CAM'];

function statusFor(apiHealth) {
  if (apiHealth.status !== 'healthy') return { label: 'Connecting to models', tone: 'warn' };
  if (!apiHealth.models_loaded) return { label: 'Models missing', tone: 'bad' };
  return { label: 'Models ready', tone: 'good' };
}

function ModalityCarousel() {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  const item = MODALITIES[index];
  const go = (step) => setIndex((current) => (current + step + MODALITIES.length) % MODALITIES.length);

  useEffect(() => {
    if (paused || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
    const id = setInterval(() => setIndex((current) => (current + 1) % MODALITIES.length), 5200);
    return () => clearInterval(id);
  }, [paused]);

  return (
    <div
      className="ml-glass ml-carousel"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      aria-roledescription="carousel"
      aria-label="The three signals"
    >
      <div className="ml-carousel-top">
        <span className="ml-carousel-key">{String(index + 1).padStart(2, '0')} / {item.key}</span>
        <div className="ml-carousel-arrows">
          <button type="button" onClick={() => go(-1)} aria-label="Previous signal">‹</button>
          <button type="button" onClick={() => go(1)} aria-label="Next signal">›</button>
        </div>
      </div>
      <div key={item.key} className="ml-carousel-body" aria-live="polite">
        <h3>{item.title}</h3>
        <p>{item.body}</p>
      </div>
      <div className="ml-carousel-dots" role="tablist" aria-label="Choose a signal">
        {MODALITIES.map((m, i) => (
          <button
            key={m.key}
            type="button"
            role="tab"
            aria-selected={i === index}
            aria-label={m.key}
            className={i === index ? 'is-active' : ''}
            onClick={() => setIndex(i)}
          />
        ))}
      </div>
    </div>
  );
}

export default function Hero({ onNavigate, apiHealth }) {
  const ready = useReady();
  const status = statusFor(apiHealth);

  return (
    <section className={`ml-hero ${ready ? 'is-ready' : ''}`} aria-label="Introduction">
      <LiquidReveal
        className="ml-hero-media"
        baseSrc={HERO_BASE}
        revealSrc={HERO_REVEAL}
        alt="A young man with curly hair looks at the camera with a neutral face; moving the pointer reveals him smiling"
      />
      <div className="ml-hero-vignette" aria-hidden="true" />

      <div className="ml-shell ml-hero-grid">
        <div className="ml-hero-copy">
          <Eyebrow className="ml-hero-rise">Multimodal Emotion AI</Eyebrow>
          <LineReveal as="h1" className="ml-hero-title" lines={['Read the feeling', 'behind every', 'scene']} play={ready} />
          <div className="ml-hero-proof ml-hero-rise">
            <span><strong>7</strong> emotions</span>
            <span><strong>3</strong> signals</span>
            <span><strong>4</strong> languages</span>
          </div>
          <div className="ml-hero-ctas ml-hero-rise">
            <PillButton variant="dark" arrow onClick={() => onNavigate('upload')}>Start Analyzing</PillButton>
            <PillButton variant="outline" onClick={() => onNavigate('discovery')}>Explore Scenes</PillButton>
          </div>
        </div>

        <div className="ml-hero-side ml-hero-rise">
          <ModalityCarousel />
          <div className="ml-glass ml-powered">
            <span className="ml-powered-label">Powered by</span>
            <ul>
              {POWERED_BY.map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* Sits between the content and the status bar, so it never runs under buttons */}
      <div className="ml-hero-watermark" aria-hidden="true"><span>MOODLENS</span></div>

      <div className="ml-shell ml-hero-bar ml-hero-rise">
        <span className={`ml-status is-${status.tone}`}><i aria-hidden="true" />{status.label}</span>
        <span className="ml-hero-bar-mid">Text, Audio, Video · MELD benchmark</span>
        <button type="button" className="ml-hero-scroll" onClick={() => scrollToTarget('#about')}>
          Scroll to explore <span aria-hidden="true">↓</span>
        </button>
      </div>
    </section>
  );
}
