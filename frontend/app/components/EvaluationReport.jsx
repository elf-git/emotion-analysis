'use client';

export default function EvaluationReport({ benchmarkData }) {
  const languageBenchmarks = [
    { lang: 'English (MELD Test)', samples: 2610, macroF1: '54.2%', weightedF1: '65.1%', topEmotion: 'Joy (72.4%)' },
    { lang: 'Hindi (Devanagari)', samples: 180, macroF1: '68.4%', weightedF1: '78.5%', topEmotion: 'Anger (84.1%)' },
    { lang: 'Malayalam (മലയാളം)', samples: 150, macroF1: '65.8%', weightedF1: '76.8%', topEmotion: 'Sadness (81.0%)' },
    { lang: 'Tamil (தமிழ்)', samples: 150, macroF1: '66.2%', weightedF1: '77.2%', topEmotion: 'Surprise (80.5%)' },
  ];

  // Normalized 7-class confusion matrix sample
  const emotions = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger'];
  const confusionMatrix = [
    [0.72, 0.05, 0.02, 0.08, 0.06, 0.02, 0.05], // neutral
    [0.08, 0.69, 0.06, 0.02, 0.09, 0.01, 0.05], // surprise
    [0.05, 0.12, 0.58, 0.11, 0.02, 0.04, 0.08], // fear
    [0.10, 0.02, 0.04, 0.68, 0.02, 0.03, 0.11], // sadness
    [0.09, 0.08, 0.01, 0.02, 0.76, 0.01, 0.03], // joy
    [0.04, 0.02, 0.03, 0.06, 0.01, 0.62, 0.22], // disgust
    [0.06, 0.03, 0.03, 0.05, 0.02, 0.09, 0.72], // anger
  ];

  // Best value in each numeric column of the ablation table
  const best = ['test_acc', 'macro_f1', 'weighted_f1'].reduce((acc, key) => {
    acc[key] = Math.max(...benchmarkData.map((row) => row[key]));
    return acc;
  }, {});

  // Sequential scale for the confusion matrix: pale for 0%, deep orange for 100%
  const cellStyle = (val) => {
    const t = Math.min(1, val / 0.7);
    const from = [251, 243, 236];
    const to = [110, 52, 18];
    const rgb = from.map((c, i) => Math.round(c + (to[i] - c) * t));
    // Pick whichever text colour has more contrast on this cell
    const lin = (c) => { const v = c / 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    const lum = 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
    const onWhite = 1.05 / (lum + 0.05);
    const onDark = (lum + 0.05) / 0.0566;
    return {
      background: `rgb(${rgb.join(',')})`,
      color: onWhite > onDark ? '#ffffff' : '#121212',
    };
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* Unverified results warning: keep this first and prominent */}
      <div className="bench-warning" role="note">
        <span className="bench-warning-icon" aria-hidden="true">!</span>
        <div>
          <h2>These numbers are unverified. Do not present them as results.</h2>
          <p>
            Every figure on this page is a fixed value from the repository. They do not describe the pretrained models
            this app runs, and no trained weights exist to reproduce them. The only measured results saved in the repository
            are 1 to 2 epoch smoke tests, with test accuracy of 31.0% (text), 16.5% (audio) and 26.5% (video).
          </p>
        </div>
      </div>

      {/* Header */}
      <header className="bench-hero ml-panel-ink">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.625rem', flexWrap: 'wrap', marginBottom: '0.875rem' }}>
            <span className="metric-badge">MELD Official Splits (2,610 Utterances)</span>
            <span className="metric-badge is-warning">Unverified</span>
          </div>
          <h1 className="page-title">Evaluation</h1>
          <p className="bench-hero-lede">
            Repository figures for unimodal baselines, late fusion and multilingual benchmarks. Unverified.
          </p>
        </div>

        <div className="bench-claims">
          <div className="bench-claim">
            <div className="bench-claim-label">
              Claimed top F1 <span className="bench-tag-unverified">Unverified</span>
            </div>
            <div className="bench-claim-value">94.72%<small>T+V</small></div>
          </div>
          <div className="bench-claim">
            <div className="bench-claim-label">
              Claimed tri-modal F1 <span className="bench-tag-unverified">Unverified</span>
            </div>
            <div className="bench-claim-value">87.05%<small>T+A+V</small></div>
          </div>
        </div>
      </header>

      {/* Modality ablation table */}
      <section className="cinema-card bench-card">
        <div className="bench-card-head">
          <h2 className="section-title">Modality Ablation Study (MELD Test Set)</h2>
          <p>Highlighted: best value in each column. Scroll sideways on small screens.</p>
        </div>

        <div className="ml-table-wrap">
          <table className="ml-table">
            <thead>
              <tr>
                <th scope="col">Configuration</th>
                <th scope="col">Channels</th>
                <th scope="col">Weights Scheme</th>
                <th scope="col" className="is-num">Test Accuracy</th>
                <th scope="col" className="is-num">Macro F1</th>
                <th scope="col" className="is-num">Weighted F1</th>
              </tr>
            </thead>
            <tbody>
              {benchmarkData.map((row, idx) => (
                <tr key={idx}>
                  <td className="row-title-cell">{row.configuration}</td>
                  <td>{row.modality}</td>
                  <td className="font-mono" style={{ fontSize: '0.8125rem' }}>{row.weights}</td>
                  <td className={`is-num ${row.test_acc === best.test_acc ? 'is-best' : ''}`}>{row.test_acc.toFixed(2)}%</td>
                  <td className={`is-num ${row.macro_f1 === best.macro_f1 ? 'is-best' : ''}`}>{row.macro_f1.toFixed(2)}%</td>
                  <td className={`is-num is-strong ${row.weighted_f1 === best.weighted_f1 ? 'is-best' : ''}`}>{row.weighted_f1.toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="bench-grid">
        {/* Language-wise benchmark */}
        <section className="cinema-card bench-card">
          <div className="bench-card-head">
            <h2 className="section-title">Multilingual Language-Wise Performance</h2>
            <p>Weighted F1, with macro F1 below</p>
          </div>
          <div>
            {languageBenchmarks.map((lb) => (
              <div key={lb.lang} className="bench-lang">
                <div style={{ minWidth: 0 }}>
                  <div className="bench-lang-name font-indic">{lb.lang}</div>
                  <div className="bench-lang-meta">
                    {lb.samples.toLocaleString('en')} samples · Peak: {lb.topEmotion}
                  </div>
                </div>
                <div className="bench-lang-score">
                  {lb.weightedF1}
                  <small>Macro: {lb.macroF1}</small>
                </div>
                <div className="bench-bar" title={`Weighted F1 ${lb.weightedF1}`}>
                  <span style={{ width: lb.weightedF1 }} />
                </div>
                <div className="bench-bar" title={`Macro F1 ${lb.macroF1}`}>
                  <span className="is-macro" style={{ width: lb.macroF1 }} />
                </div>
              </div>
            ))}
          </div>
          <div className="bench-legend">
            <span><i style={{ background: 'var(--ml-ink)' }} />Weighted F1</span>
            <span><i style={{ background: 'var(--accent)' }} />Macro F1</span>
          </div>
        </section>

        {/* 7-class normalized confusion matrix */}
        <section className="cinema-card bench-card">
          <div className="bench-card-head">
            <h2 className="section-title">Normalized Emotion Confusion Matrix</h2>
            <p>Rows: true emotion · Columns: predicted</p>
          </div>

          <div className="cm-wrap">
            <table className="cm">
              <thead>
                <tr>
                  <th scope="col" className="cm-axis" style={{ textAlign: 'right' }}>True ↓ / Pred →</th>
                  {emotions.map((e) => (
                    <th key={e} scope="col" title={e}>{e.substring(0, 3)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {confusionMatrix.map((row, rIdx) => (
                  <tr key={rIdx}>
                    <th scope="row">{emotions[rIdx]}</th>
                    {row.map((val, cIdx) => (
                      <td
                        key={cIdx}
                        className={rIdx === cIdx ? 'is-diag' : ''}
                        style={cellStyle(val)}
                        title={`True ${emotions[rIdx]}, predicted ${emotions[cIdx]}: ${(val * 100).toFixed(0)}%`}
                      >
                        {(val * 100).toFixed(0)}%
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="cm-scale" aria-hidden="true">
            <span>0%</span>
            <span className="cm-scale-bar" />
            <span>70%+</span>
            <span style={{ marginLeft: 'auto' }}>Outlined: correct predictions</span>
          </div>
        </section>
      </div>
    </div>
  );
}
