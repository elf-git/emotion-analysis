'use client';

import { useEffect, useRef, useState } from 'react';
import { scrollToTarget } from '../../lib/scroll';
import { HistoryTile, Row, SceneTile } from '../Rows';
import {
  AnimatedLink,
  ArrowIcon,
  Eyebrow,
  LineReveal,
  PillButton,
  Reveal,
  SparkMark,
  TagChip,
  WordReveal,
} from './ui';

export const REPO_URL = 'https://github.com/elf-git/emotion-analysis';
export const MELD_URL = 'https://affective-meld.github.io/';

export function About() {
  return (
    <section id="about" className="ml-section ml-about">
      <SparkMark className="ml-about-mark" color="currentColor" />
      <div className="ml-shell">
        <Eyebrow>About MoodLens</Eyebrow>
        <WordReveal
          className="ml-about-statement"
          text="MoodLens reads a scene the way people do. It listens to the dialogue, hears the voice and watches the face, then fuses all three into one emotion for every moment."
          muted="And it shows its working: which words, which tone and which part of the face led to each result."
        />
        <Reveal className="ml-about-foot">
          <div className="ml-about-links">
            <AnimatedLink href={REPO_URL}>GitHub</AnimatedLink>
            <AnimatedLink href={MELD_URL}>MELD dataset</AnimatedLink>
            <AnimatedLink onClick={() => scrollToTarget('#stats')}>By the numbers</AnimatedLink>
          </div>
          <PillButton variant="outline" arrow onClick={() => scrollToTarget('#how')}>How it works</PillButton>
        </Reveal>
      </div>
    </section>
  );
}

export function Band() {
  return (
    <section className="ml-shell ml-band" aria-label="Text and audio become emotion">
      <Reveal className="ml-band-tile is-light">Text</Reveal>
      <Reveal className="ml-band-tile is-accent" delay={80}>Audio</Reveal>
      <Reveal className="ml-band-tile is-dark" delay={160} aria-hidden="true">
        <ArrowIcon className="ml-band-arrow" />
      </Reveal>
      <Reveal className="ml-band-tile is-ghost" delay={240}>Emotion</Reveal>
    </section>
  );
}

export function FeatureCards({ onNavigate, onLoadDemo }) {
  const cards = [
    {
      title: 'Analyze a clip',
      text: 'Upload a video or paste a YouTube link. MoodLens splits it into short segments and reads each one.',
      tags: ['Upload', 'YouTube', 'Auto language'],
      action: () => onNavigate('upload'),
      label: 'Open the analyzer',
    },
    {
      title: 'Discover scenes',
      text: 'Search film scenes by movie, character, language or emotion, and send any of them straight to analysis.',
      tags: ['Search', 'Featured scenes', 'Multilingual'],
      action: () => onNavigate('discovery'),
      label: 'Open Discover',
    },
    {
      title: 'Try a sample scene',
      text: 'Open a worked example: a Malayalam dinner-table argument, segment by segment, with the timeline and transcript.',
      tags: ['Timeline', 'Segments', 'Transcript'],
      action: () => onLoadDemo('ml'),
      label: 'Open the sample',
    },
    {
      title: 'Benchmarks',
      text: 'See how each signal and each fusion setting compares on the MELD benchmark, with the caveats stated plainly.',
      tags: ['MELD', 'Ablation', 'F1'],
      action: () => onNavigate('evaluation'),
      label: 'Open benchmarks',
    },
  ];

  return (
    <section className="ml-section ml-shell">
      <div className="ml-section-head">
        <Eyebrow>What you can do</Eyebrow>
        <LineReveal className="ml-h2" lines={['Every tool, one', 'lens on emotion']} />
      </div>
      <div className="ml-cards">
        {cards.map((card, i) => (
          <Reveal key={card.title} as="article" className="ml-card" delay={i * 80}>
            <button type="button" className="ml-card-hit" onClick={card.action} aria-label={card.label} />
            <span className="ml-card-badge" aria-hidden="true"><ArrowIcon /></span>
            <SparkMark className="ml-card-mark" color="currentColor" />
            <div className="ml-card-body">
              <h3>{card.title}</h3>
              <p>{card.text}</p>
              <div className="ml-card-tags">
                {card.tags.map((tag) => (
                  <TagChip key={tag} dark>{tag}</TagChip>
                ))}
              </div>
            </div>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

export function ServiceRows({ onNavigate, hasResult }) {
  const rows = [
    {
      title: 'Text Emotion Analysis',
      text: 'Transcribes speech with Whisper and scores every line with DistilRoBERTa. Non-English lines are scored both directly and through an English translation.',
      screen: 'transcript',
    },
    {
      title: 'Audio Prosody Analysis',
      text: 'wav2vec 2.0 reads emotion from the voice, alongside measured pitch and loudness for each segment.',
      screen: 'segment',
    },
    {
      title: 'Video Facial Analysis',
      text: 'Faces are found in sampled frames and read by a Vision Transformer, with a Grad-CAM heatmap of what it looked at.',
      screen: 'explainability',
    },
    {
      title: 'Multimodal Fusion and Explainability',
      text: 'Late fusion combines the three readings. A missing signal is left out, never counted as neutral, and the share each signal contributed is shown.',
      screen: 'dashboard',
    },
  ];

  return (
    <section id="how" className="ml-section ml-shell">
      <div className="ml-section-head is-split">
        <div>
          <Eyebrow>How it works</Eyebrow>
          <LineReveal className="ml-h2" lines={['Three signals,', 'one reading']} />
        </div>
        <p className="ml-section-lede">
          {hasResult
            ? 'Each row opens that part of your latest result.'
            : 'Each row opens the analyzer. Once a clip is analyzed, the rows open that part of the result.'}
        </p>
      </div>
      <div className="ml-rows">
        {rows.map((row, i) => (
          <Reveal key={row.title} delay={i * 60}>
            <button type="button" className="ml-row" onClick={() => onNavigate(hasResult ? row.screen : 'upload')}>
              <span className="ml-row-index">{String(i + 1).padStart(2, '0')}</span>
              <span className="ml-row-title">{row.title}</span>
              <span className="ml-row-text">{row.text}</span>
              <span className="ml-row-badge" aria-hidden="true"><ArrowIcon /></span>
            </button>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

const STATS = [
  { value: 7, label: 'Emotions recognised', note: 'Neutral, joy, surprise, sadness, fear, disgust, anger' },
  { value: 3, label: 'Signals fused', note: 'Dialogue, voice and facial expression' },
  { value: 4, label: 'Languages', note: 'English, Hindi, Malayalam and Tamil' },
  { value: 13708, label: 'MELD utterances', note: 'Train, dev and test splits of the benchmark' },
];

const clamp01 = (n) => Math.min(1, Math.max(0, n));

export function StatsPanel() {
  const ref = useRef(null);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      // Show the final numbers straight away
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setProgress(1);
      return undefined;
    }
    let raf = 0;
    const update = () => {
      raf = 0;
      const el = ref.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const vh = window.innerHeight;
      // 0 when the top touches the bottom of the screen, 1 when its middle reaches the middle
      const next = clamp01((vh - rect.top) / (vh / 2 + rect.height / 2));
      setProgress((current) => (current >= 1 ? 1 : Math.max(current, next)));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, []);

  const eased = 1 - Math.pow(1 - progress, 3);

  return (
    <section id="stats" className="ml-shell ml-section" aria-label="MoodLens in numbers">
      <div ref={ref} className="ml-stats">
        <div className="ml-stats-head">
          <Eyebrow dark>By the numbers</Eyebrow>
          <p>What MoodLens reads, and the benchmark it is measured against.</p>
        </div>
        <dl className="ml-stats-grid">
          {STATS.map((stat) => (
            <div key={stat.label} className="ml-stat">
              <dt>{stat.label}</dt>
              <dd className="ml-stat-value ml-tabular">{Math.round(stat.value * eased).toLocaleString('en-US')}</dd>
              <dd className="ml-stat-note">{stat.note}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}

export function Library({ history, scenes, onOpenHistory, onOpenScene }) {
  if (!history.length && !scenes.length) return null;
  return (
    <section className="ml-section ml-shell ml-library" aria-label="Library">
      <div className="ml-section-head">
        <Eyebrow>Library</Eyebrow>
        <LineReveal className="ml-h2" lines={['Pick up where', 'you left off']} />
      </div>
      <div className="rows">
        {history.length > 0 && (
          <Row title="Recently analyzed">
            {history.map((item) => (
              <HistoryTile key={item.key} item={item} onOpen={onOpenHistory} />
            ))}
          </Row>
        )}
        {scenes.length > 0 && (
          <Row title="From the scene library">
            {scenes.map((scene) => (
              <SceneTile key={scene.video_id} scene={scene} onOpen={onOpenScene} />
            ))}
          </Row>
        )}
      </div>
    </section>
  );
}
