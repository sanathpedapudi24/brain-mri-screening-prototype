import { useEffect, useRef, useState } from 'react'

const DISCLAIMER = 'Research screening aid only. This result is not a diagnosis and must not replace interpretation by a qualified clinician.'
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_BYTES = 10 * 1024 * 1024

function Brand({ onClick }) {
  return <button className="brand" onClick={onClick} aria-label="NeuroScan overview">
    <span className="brand-mark">N</span>
    <span>neuroscan<span className="brand-dot">.</span></span>
  </button>
}

function Landing({ onStart }) {
  return <div className="landing-page">
    <header className="landing-nav page-width">
      <Brand onClick={onStart} />
      <nav aria-label="Main navigation">
        <a href="#how-it-works">How it works</a>
        <a href="#limits">Use and limits</a>
      </nav>
      <button className="nav-start" onClick={onStart}>Open scan workspace <span>↗</span></button>
    </header>

    <main className="page-width">
      <section className="hero-section">
        <div className="hero-copy">
          <p className="eyebrow"><span className="eyebrow-line" /> Brain MRI image review</p>
          <h1>One scan.<br /><em>A clearer review.</em></h1>
          <p className="hero-lead">See a model’s image classification beside the regions that influenced its result. Built for research and learning, with clinician review always in the loop.</p>
          <div className="hero-actions">
            <button className="primary-button" onClick={onStart}>Start a scan <span>→</span></button>
            <a className="text-link" href="#how-it-works">See the review flow <span>↓</span></a>
          </div>
          <div className="hero-meta"><span>JPEG · PNG · WebP</span><span>One image per review</span><span>Local prototype</span></div>
        </div>

        <aside className="sample-card" aria-label="Example model output">
          <div className="sample-card-head"><span className="sample-kicker">Example review</span><span className="sample-dot"><i /> Test sample</span></div>
          <div className="sample-images">
            <figure><div className="sample-image"><img src="/demo-scan.jpg" alt="Example brain MRI scan" /></div><figcaption>Original scan</figcaption></figure>
            <figure><div className="sample-image"><img src="/demo-heatmap.png" alt="Grad-CAM overlay for this example" /></div><figcaption>Model attention map</figcaption></figure>
          </div>
          <div className="sample-result"><div><span className="result-overline">Model output</span><strong>Pituitary</strong></div><div className="sample-score"><strong>98.7%</strong><span>model score</span></div></div>
          <p className="sample-caption">One test-set example, shown for interface preview. Scores vary and are not calibrated probabilities.</p>
          <p className="attribution">Sample image: Masoud Nickparvar’s Brain Tumor MRI Dataset, CC BY 4.0.</p>
        </aside>
      </section>

      <section className="flow-section" id="how-it-works">
        <div className="flow-heading"><span className="eyebrow">A simple review flow</span><p>Three steps, one consistent report</p></div>
        <div className="flow-steps">
          <article><span>01</span><h2>Upload</h2><p>Choose one MRI image. The service checks that it looks scan-like before inference.</p></article>
          <article><span>02</span><h2>Review</h2><p>See the model label, score, class scores, and Grad-CAM visualization together.</p></article>
          <article><span>03</span><h2>Print</h2><p>Print or save a structured report using the same template for every result.</p></article>
        </div>
      </section>

      <section className="limits-section" id="limits"><span className="notice-icon">i</span><p><strong>Research prototype only.</strong> It can reject obvious non-scan images, but this appearance check is not a validated brain or MRI detector. A result can be wrong. Do not use it for diagnosis or treatment decisions.</p><button onClick={onStart}>Continue to workspace <span>→</span></button></section>
    </main>

    <footer className="landing-footer page-width"><span>NEUROSCAN <span className="brand-dot">/</span> RESEARCH IMAGE REVIEW</span><span>Model output requires independent clinical interpretation.</span></footer>
  </div>
}

function Workspace({ onHome }) {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [reportDate, setReportDate] = useState('')

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  function chooseFile(next) {
    if (!next) return
    setError(''); setResult(null); setReportDate(''); setFile(null); setPreview('')
    if (inputRef.current) inputRef.current.value = ''
    if (!ACCEPTED_TYPES.includes(next.type)) { setError('Choose a JPEG, PNG, or WebP image.'); return }
    if (next.size > MAX_BYTES) { setError('The image must be smaller than 10 MiB.'); return }
    setFile(next)
    setPreview(URL.createObjectURL(next))
  }

  function clearScan() {
    setFile(null); setPreview(''); setResult(null); setError(''); setReportDate('')
    if (inputRef.current) inputRef.current.value = ''
  }

  async function analyze() {
    if (!file || busy) return
    setBusy(true); setError(''); setResult(null); setReportDate('')
    try {
      const body = new FormData()
      body.append('file', file)
      const response = await fetch('/api/analyze', { method: 'POST', body })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Analysis could not be completed.')
      setResult(data)
      setReportDate(new Date().toLocaleString())
    } catch (err) {
      setError(err.message || 'Could not connect to the analysis service.')
    } finally {
      setBusy(false)
    }
  }

  const scores = Object.entries(result?.class_probabilities || {}).sort((a, b) => b[1] - a[1])
  const uncertain = result?.prediction === 'uncertain'

  return <div className="workspace-page">
    <header className="workspace-nav page-width"><div className="workspace-brand"><Brand onClick={onHome} /><span className="nav-divider" /><span className="workspace-name">Scan workspace</span></div><button className="back-link" onClick={onHome}>← Overview</button></header>
    <main className="page-width workspace-main">
      <div className="workspace-title"><div><p className="eyebrow"><span className="eyebrow-line" /> Research image review</p><h1>Review a brain MRI image</h1><p>Upload one scan, check the model output, then print a consistent report.</p></div><div className="step-track"><span className={file ? 'step-active' : ''}>01 <small>Upload</small></span><i /><span className={result ? 'step-active' : ''}>02 <small>Review</small></span></div></div>
      <div className="safety-banner"><span className="notice-icon">i</span><p><strong>For research use only.</strong> The scan check rejects obvious non-MRI images, but does not prove an image is a brain MRI. Every model result can be wrong.</p></div>

      <section className="workspace-grid">
        <section className="panel upload-panel" aria-labelledby="upload-heading">
          <div className="panel-heading"><span className="step-number">01</span><div><h2 id="upload-heading">Upload scan</h2><p>JPG, PNG, or WebP · up to 10 MiB</p></div></div>
          <input ref={inputRef} className="visually-hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={e => chooseFile(e.target.files?.[0])} />
          {!preview ? <button className="dropzone" onClick={() => inputRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); chooseFile(e.dataTransfer.files?.[0]) }}><span className="upload-glyph">↑</span><strong>Drop one image here</strong><span>or <u>browse files</u></span><small>The image is checked before a class is returned</small></button> : <div className="preview-wrap"><img src={preview} alt="Selected image preview" /><div className="preview-top-actions"><button className="small-action" onClick={() => inputRef.current?.click()}>Replace image</button><button className="small-action clear-action" onClick={clearScan}>Clear</button></div><div className="filename">{file?.name}</div></div>}
          {error && <div className="error-box" role="alert"><strong>Image not analyzed</strong><span>{error}</span><small>Clear this image or choose another file to try again.</small></div>}
          <button className="primary-button analyze-button" disabled={!file || busy} onClick={analyze}>{busy ? <><span className="spinner" /> Checking image</> : <>Check image <span>→</span></>}</button>
          <p className="privacy-note">Image is sent to the local development server for analysis.</p>
        </section>

        <section className="panel result-panel" aria-labelledby="result-heading">
          <div className="panel-heading"><span className="step-number">02</span><div><h2 id="result-heading">Review output</h2><p>Classification, score, and model attention</p></div></div>
          {!result ? <div className="empty-result"><div className="empty-mark"><span /><span /><span /></div><strong>Your review will appear here</strong><p>Upload a brain MRI image to begin.<br />No class is shown for rejected or uncertain images.</p></div> : <div className={`result-content ${uncertain ? 'result-uncertain' : ''}`}>
            <div className="result-summary-row"><span className={`result-status ${uncertain ? 'status-uncertain' : ''}`}><i />{uncertain ? 'Uncertain result' : 'Model output'}</span><span className="confidence">{Math.round(result.confidence * 100)}% model score</span></div>
            <h3>{uncertain ? 'No class returned' : result.prediction.replaceAll('_', ' ')}</h3>
            <p className="summary">{result.summary}</p>
            {!uncertain && <>
              <div className="images-row"><figure><img src={preview} alt="Original uploaded image" /><figcaption>Original image</figcaption></figure><figure>{result.heatmap_data_url ? <img src={result.heatmap_data_url} alt="Grad-CAM model attention overlay" /> : <div className="no-map">Attention map unavailable</div>}<figcaption>Grad-CAM attention map</figcaption></figure></div>
              <div className="scores-block"><div className="scores-title"><strong>Class scores</strong><span>Not calibrated probabilities</span></div>{scores.map(([label, score]) => <div className="score-row" key={label}><span>{label.replaceAll('_', ' ')}</span><div className="score-track"><i style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%` }} /></div><b>{Math.round(score * 100)}%</b></div>)}</div>
            </>}
            <p className="disclaimer">{result.disclaimer || DISCLAIMER}</p>
            <button className="print-button" onClick={() => window.print()}>Print / save report <span>↗</span></button>
            <button className="new-scan-link" onClick={clearScan}>Clear result and choose another image</button>
          </div>}
        </section>
      </section>
      <p className="workspace-footnote">The visual check is a conservative appearance filter, not a validated brain/MRI detector. Never use this prototype to rule disease in or out.</p>
    </main>

    {result && <section className="print-report" aria-label="Printable model output report">
      <header className="report-header"><div className="report-brand"><span className="brand-mark">N</span><span>neuroscan<span className="brand-dot">.</span></span></div><div className="report-header-right"><span>RESEARCH IMAGE REVIEW</span><strong>Model output report</strong></div></header>
      <div className="report-rule" />
      <section className="report-meta"><div><span>FILE</span><strong>{file?.name || 'Uploaded image'}</strong></div><div><span>GENERATED</span><strong>{reportDate}</strong></div><div><span>INPUT CHECK</span><strong>Image passed appearance filter</strong></div></section>
      <section className="report-result"><div><span className="report-section-label">MODEL OUTPUT</span><h1>{uncertain ? 'Uncertain' : result.prediction.replaceAll('_', ' ')}</h1><p>{result.summary}</p></div><div className="report-score"><strong>{Math.round(result.confidence * 100)}%</strong><span>Model score<br />not calibrated</span></div></section>
      {!uncertain && <>
        <section className="report-images"><figure><img src={preview} alt="Original uploaded image" /><figcaption>Original image</figcaption></figure><figure>{result.heatmap_data_url ? <img src={result.heatmap_data_url} alt="Grad-CAM attention map" /> : <div className="no-map">Attention map unavailable</div>}<figcaption>Grad-CAM attention map</figcaption></figure></section>
        <section className="report-class-scores"><h2>Class scores</h2><div className="report-score-grid">{scores.map(([label, score]) => <div key={label}><span>{label.replaceAll('_', ' ')}</span><strong>{(score * 100).toFixed(1)}%</strong></div>)}</div></section>
      </>}
      <section className="report-notes"><h2>Important limitations</h2><p>This report summarizes an experimental image classifier. A scan appearance check does not confirm that the upload is a brain MRI. Scores are not calibrated probabilities, the attention map is not a lesion outline, and this output is not a diagnosis.</p><p><strong>Clinical review:</strong> A qualified clinician must interpret the imaging. Do not use this report to make or delay medical decisions.</p></section>
      <footer className="report-footer"><span>NEUROSCAN · RESEARCH PROTOTYPE</span><span>{DISCLAIMER}</span></footer>
    </section>}
  </div>
}

export default function App() {
  const [screen, setScreen] = useState('landing')
  const [workspaceKey, setWorkspaceKey] = useState(0)
  function showWorkspace() { setScreen('workspace'); setWorkspaceKey(value => value + 1); window.scrollTo({ top: 0, behavior: 'smooth' }) }
  function showLanding() { setScreen('landing'); window.scrollTo({ top: 0, behavior: 'smooth' }) }
  return screen === 'landing' ? <Landing onStart={showWorkspace} /> : <Workspace key={workspaceKey} onHome={showLanding} />
}
