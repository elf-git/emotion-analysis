'use client';

import { useEffect, useState } from 'react';
import ProgressBar from '../ProgressBar';
import { Eyebrow, LineReveal } from './ui';
import { apiUrl } from '../../lib/api';

// The chips double as the list of emotions the search understands
export const EMOTION_CHIPS = [
  { emotion: 'sadness', label: 'Sad', query: 'sad videos', color: '#60a5fa' },
  { emotion: 'joy', label: 'Happy', query: 'funny videos', color: '#fbbf24' },
  { emotion: 'anger', label: 'Angry', query: 'angry videos', color: '#f87171' },
  { emotion: 'fear', label: 'Scary', query: 'scary videos', color: '#c084fc' },
  { emotion: 'surprise', label: 'Surprising', query: 'surprising plot twist videos', color: '#38bdf8' },
  { emotion: 'disgust', label: 'Disgusting', query: 'disgusting videos', color: '#34d399' },
  { emotion: 'neutral', label: 'Calm', query: 'calm relaxing videos', color: '#94a3b8' },
];

const LABELS = Object.fromEntries(EMOTION_CHIPS.map((chip) => [chip.emotion, chip.label]));
const SKELETON_CARDS = 6;

// Responses for this visit, so going to Results and back does not search again
const responseCache = new Map();

function SearchIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
      <circle cx="11" cy="11" r="7" />
      <path d="m20 20-3.5-3.5" />
    </svg>
  );
}

/** Pill search field with the emotion chips under it. */
export function EmotionSearchBar({ initialQuery = '', activeEmotion = null, onSearch, busy = false, autoFocus = false }) {
  // The parent remounts this with a key when a new search starts, so this stays in step
  const [query, setQuery] = useState(initialQuery);

  const submit = (event) => {
    event.preventDefault();
    if (query.trim()) onSearch(query.trim());
  };

  return (
    <div className="ml-es-bar">
      <form className="ml-es-form" role="search" onSubmit={submit}>
        <span className="ml-es-icon"><SearchIcon /></span>
        <input
          className="ml-es-input"
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder='Try "sad videos" or "funny cat videos"'
          aria-label="Search videos by emotion"
          maxLength={200}
          autoFocus={autoFocus}
        />
        <button type="submit" className="ml-es-submit" disabled={busy || !query.trim()}>
          {busy ? 'Searching…' : 'Search'}
        </button>
      </form>
      <div className="ml-es-chips" role="group" aria-label="Search by emotion">
        {EMOTION_CHIPS.map((chip) => (
          <button
            key={chip.emotion}
            type="button"
            className={`ml-es-chip${activeEmotion === chip.emotion ? ' is-active' : ''}`}
            onClick={() => {
              setQuery(chip.query);
              onSearch(chip.query);
            }}
            disabled={busy}
          >
            <i style={{ background: chip.color }} aria-hidden="true" />
            {chip.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/** Home page entry point: searching here opens Discover with the results. */
export function EmotionSearchHome({ onSearch }) {
  return (
    <section className="ml-section ml-shell ml-es-home" id="search">
      <div className="ml-section-head">
        <Eyebrow>Search by feeling</Eyebrow>
        <LineReveal className="ml-h2" lines={['Find videos by', 'how they feel']} />
        <p className="ml-es-lede">
          Search like you would on YouTube. MoodLens reads every result and ranks it by the emotion you asked for.
        </p>
      </div>
      <EmotionSearchBar onSearch={onSearch} />
    </section>
  );
}

function ResultCard({ video, analyzingUrl, analysisProgress, analysisStage, onAnalyze }) {
  const isAnalyzing = analyzingUrl === video.url;
  const percent = video.confidence == null ? null : Math.round(video.confidence * 100);

  return (
    <article className="ml-es-card">
      <a className="ml-es-thumb" href={video.url} target="_blank" rel="noopener noreferrer" tabIndex={-1}>
        {/* YouTube thumbnails, so a plain img keeps them off the image optimiser */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={video.thumbnail} alt="" loading="lazy" />
        {video.duration_text && <span className="ml-es-duration">{video.duration_text}</span>}
      </a>
      <div className="ml-es-card-body">
        <span className="ml-es-badge" style={{ '--emotion': video.emotion_color }}>
          <i aria-hidden="true" />
          {LABELS[video.emotion] || video.emotion}
          {percent != null && <b>{percent}%</b>}
        </span>
        <h3 className="ml-es-title" title={video.title}>{video.title}</h3>
        <p className="ml-es-channel">{video.channel}</p>
        {isAnalyzing ? (
          <ProgressBar progress={analysisProgress} stage={analysisStage} title="Analyzing with MoodLens" />
        ) : (
          <div className="ml-es-actions">
            <a className="ml-es-btn is-light" href={video.url} target="_blank" rel="noopener noreferrer">Watch</a>
            <button
              type="button"
              className="ml-es-btn is-dark"
              onClick={() => onAnalyze(video)}
              disabled={Boolean(analyzingUrl)}
            >
              Analyze with MoodLens
            </button>
          </div>
        )}
      </div>
    </article>
  );
}

/**
 * Discover tab: the search bar plus the ranked results.
 * request is { query, nonce } from the page, so a search started on the home page runs here.
 */
export default function EmotionSearch({ request, onRequest, onAnalyze, analyzingUrl, analysisProgress, analysisStage }) {
  const query = request?.query || '';
  const requestKey = query ? `${query.toLowerCase()}|${request.nonce}` : null;
  const [finished, setFinished] = useState(() => (requestKey && responseCache.get(requestKey)) || null);

  useEffect(() => {
    if (!requestKey || responseCache.has(requestKey)) return undefined;
    const controller = new AbortController();
    fetch(apiUrl(`/api/search/emotion?q=${encodeURIComponent(query)}&limit=12`), { signal: controller.signal })
      .then(async (res) => {
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `Search failed (status ${res.status})`);
        return body;
      })
      .then((data) => {
        const entry = { key: requestKey, data, error: null };
        responseCache.set(requestKey, entry);
        setFinished(entry);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setFinished({ key: requestKey, data: null, error: err.message || 'Search failed.' });
      });
    return () => controller.abort();
  }, [requestKey, query]);

  // Only a response for the current request counts; anything else means it is still loading
  const current = finished?.key === requestKey ? finished : null;
  let status = 'idle';
  if (requestKey) status = current ? (current.error ? 'error' : 'done') : 'loading';
  const data = current?.data || null;
  const error = current?.error || null;
  const results = data?.results || [];

  const analyze = (video) => {
    onAnalyze({
      video_id: video.id,
      video_url: video.url,
      title: video.title,
      channel_name: video.channel,
      emotion: video.emotion,
    });
  };

  return (
    <section className="ml-es" aria-labelledby="emotion-search-heading">
      <div className="ml-es-head ml-panel-ink">
        <h1 id="emotion-search-heading" className="page-title">Search by emotion</h1>
        <p>Type what you want to watch. Results come from YouTube and are ranked by how strongly their title and description read as that emotion.</p>
        <EmotionSearchBar
          key={requestKey || 'empty'}
          initialQuery={query}
          activeEmotion={status !== 'idle' ? data?.emotion : null}
          onSearch={onRequest}
          busy={status === 'loading'}
        />
      </div>

      {status === 'done' && data && (
        <p className="ml-es-summary" aria-live="polite">
          Showing <strong>{LABELS[data.emotion] || data.emotion}</strong> videos
          {data.topic ? <> about <strong>{data.topic}</strong></> : null}
          {data.parsed_by === 'model' ? ' (emotion read from your words)' : ''}
          {data.source === 'youtube' && data.took_ms ? ` · ${(data.took_ms / 1000).toFixed(1)}s` : ''}
        </p>
      )}
      {status === 'done' && data?.message && <p className="ml-es-notice" role="status">{data.message}</p>}

      {status === 'loading' && (
        <>
          <p className="ml-es-summary" aria-live="polite">Searching YouTube and reading each result…</p>
          <div className="ml-es-grid" aria-hidden="true">
            {Array.from({ length: SKELETON_CARDS }, (_, i) => (
              <div key={i} className="ml-es-card is-skeleton">
                <div className="ml-es-thumb" />
                <div className="ml-es-card-body">
                  <span className="ml-es-line is-short" />
                  <span className="ml-es-line" />
                  <span className="ml-es-line is-mid" />
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {status === 'error' && (
        <div className="ml-es-empty" role="alert">
          <h3>Search didn&apos;t work</h3>
          <p>{error}</p>
          <button type="button" className="ml-es-btn is-dark" onClick={() => onRequest(query)}>Try again</button>
        </div>
      )}

      {status === 'done' && results.length > 0 && (
        <div className="ml-es-grid">
          {results.map((video) => (
            <ResultCard
              key={video.id}
              video={video}
              analyzingUrl={analyzingUrl}
              analysisProgress={analysisProgress}
              analysisStage={analysisStage}
              onAnalyze={analyze}
            />
          ))}
        </div>
      )}

      {status === 'done' && results.length === 0 && (
        <div className="ml-es-empty">
          <h3>No videos found</h3>
          <p>Try other words, or pick one of the emotions above.</p>
        </div>
      )}
    </section>
  );
}
