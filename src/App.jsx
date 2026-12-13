import { useEffect, useMemo, useState } from 'react'
import Papa from 'papaparse'
import { ArrowDownToLine, ArrowLeft, ArrowRight, Check, ChevronRight, CircleHelp, Database, FileSpreadsheet, Gauge, Network, RotateCcw, Sparkles, X } from 'lucide-react'
import { FileUploader } from '@/components/stepwise/file-uploader'
import { Chip } from '@/components/stepwise/chip'
import { Button as StepwiseButton } from '@/components/stepwise/button'
import { Progress } from '@/components/stepwise/progress'
import { Select } from '@/components/stepwise/select'
import { computeMetrics, inferTask, kFolds, modelPool, prepareFold, runModel, stratifiedFolds } from './models.js'
import './App.css'

const steps = ['Upload', 'Inspect', 'Prepare', 'Benchmark']
// Bundled real datasets live in public/datasets/ (see datasets/index.json,
// built by scripts/build-library.mjs). The white wine file has 600 blanked
// cells in a few numeric columns so the cleaning stage has real gaps to
// impute; it carries 741 duplicate rows after blanking.

const PRIMARY_BG = 'bg-[#405737]'

function parseCsv(text) {
  const parsed = Papa.parse(text, { header: true, skipEmptyLines: true, dynamicTyping: false })
  if (parsed.errors.length) throw new Error(parsed.errors[0].message)
  const rows = parsed.data.filter(row => Object.values(row).some(value => String(value).trim()))
  if (!rows.length || !parsed.meta.fields?.length) throw new Error('This CSV has no readable header and rows.')
  if (parsed.meta.fields.length < 2) throw new Error('Add at least one feature column and one target column.')
  return { rows, columns: parsed.meta.fields }
}

function profile(rows, columns) {
  const missing = Object.fromEntries(columns.map(c => [c, rows.filter(r => r[c] == null || String(r[c]).trim() === '').length]))
  const duplicateCount = rows.length - new Set(rows.map(row => JSON.stringify(columns.map(c => row[c] ?? '')))).size
  return { missing, duplicateCount, columns: columns.map(name => {
    const values = rows.map(r => String(r[name] ?? '').trim()).filter(Boolean)
    const numericCount = values.filter(v => Number.isFinite(Number(v))).length
    return { name, type: values.length && numericCount === values.length ? 'Numeric' : 'Category', missing: missing[name], unique: new Set(values).size }
  }) }
}

function yieldFrame() { return new Promise(resolve => setTimeout(resolve, 16)) }

async function profileAsync(rows, columns, onProgress) {
  const stats = new Map(columns.map(name => [name, { missing: 0, unique: new Set(), numeric: 0, filled: 0, sample: '' }]))
  for (let start = 0; start < rows.length; start += 150) {
    const end = Math.min(rows.length, start + 150)
    for (let i = start; i < end; i++) {
      columns.forEach(name => {
        const s = stats.get(name), v = String(rows[i][name] ?? '').trim()
        if (!v) s.missing++
        else { s.unique.add(v); if (Number.isFinite(Number(v))) s.numeric++; s.filled++; if (!s.sample) s.sample = v }
      })
    }
    onProgress?.(end / rows.length * 85)
    await yieldFrame()
  }
  const keyOf = row => JSON.stringify(columns.map(c => row[c] ?? ''))
  let duplicateCount = 0
  const seenKeys = new Set()
  for (let start = 0; start < rows.length; start += 300) {
    const end = Math.min(rows.length, start + 300)
    for (let i = start; i < end; i++) { const k = keyOf(rows[i]); if (seenKeys.has(k)) duplicateCount++; else seenKeys.add(k) }
    onProgress?.(85 + end / rows.length * 15)
    await yieldFrame()
  }
  return {
    missing: Object.fromEntries(columns.map(c => [c, stats.get(c).missing])),
    duplicateCount,
    columns: columns.map(name => { const s = stats.get(name); return { name, type: s.filled && s.numeric === s.filled ? 'Numeric' : 'Category', missing: s.missing, unique: s.unique.size, sample: s.sample } }),
  }
}

async function cleanRowsAsync(rows, columns, onProgress) {
  const unique = new Map()
  for (let start = 0; start < rows.length; start += 300) {
    const end = Math.min(rows.length, start + 300)
    for (let i = start; i < end; i++) unique.set(JSON.stringify(columns.map(c => rows[i][c] ?? '')), rows[i])
    onProgress?.(end / rows.length * 40)
    await yieldFrame()
  }
  const uniqueRows = [...unique.values()]
  const medians = {}, modes = {}
  columns.forEach(c => {
    const vals = uniqueRows.map(r => String(r[c] ?? '').trim()).filter(Boolean)
    const nums = vals.map(Number).filter(Number.isFinite)
    if (vals.length && nums.length === vals.length) { nums.sort((a,b)=>a-b); medians[c] = nums[Math.floor(nums.length/2)] }
    else if (vals.length) modes[c] = vals.sort((a,b)=>vals.filter(x=>x===b).length-vals.filter(x=>x===a).length)[0]
  })
  const cleaned = []
  for (let start = 0; start < uniqueRows.length; start += 300) {
    const end = Math.min(uniqueRows.length, start + 300)
    for (let i = start; i < end; i++) cleaned.push(Object.fromEntries(columns.map(c => [c, String(uniqueRows[i][c] ?? '').trim() ? uniqueRows[i][c] : String(medians[c] ?? modes[c] ?? '')])))
    onProgress?.(40 + end / uniqueRows.length * 60)
    await yieldFrame()
  }
  return cleaned
}

async function benchmarkAsync(rows, columns, target, onProgress) {
  const y = rows.map(r => String(r[target]))
  const pool = modelPool(rows, columns, target)
  if (rows.length < 12) throw new Error('Use at least 12 rows for a train/test benchmark.')
  let foldCount = 5
  if (pool.task === 'classification') {
    if (new Set(y).size < 2) throw new Error('The target column must contain at least two classes.')
    const classes = [...new Set(y)]
    if (classes.some(label => y.filter(value => value === label).length < 2)) throw new Error('Each target class needs at least 2 rows for cross-validation.')
    foldCount = Math.min(5, Math.min(...classes.map(label => y.filter(value => value === label).length)))
  }
  const folds = pool.task === 'regression' ? kFolds(y.length, foldCount) : stratifiedFolds(y, foldCount)
  const totalWork = pool.names.length * y.length
  let doneWork = 0
  const results = []
  for (let mi = 0; mi < pool.names.length; mi++) {
    const name = pool.names[mi]
    let tested = 0, elapsed = 0
    const yTrueAll = [], yPredAll = []
    for (let fi = 0; fi < folds.length; fi++) {
      const test = folds[fi], testSet = new Set(test)
      const train = y.map((_, i) => i).filter(i => !testSet.has(i))
      const fold = prepareFold(rows, columns, target, train, test)
      const foldClasses = [...new Set(fold.ytr)].sort()
      const { predictions, computeMs } = runModel(name, { Xtr: fold.Xtr, ytr: fold.ytr, Xte: fold.Xte, scaleXtr: fold.scale(fold.Xtr), scaleXte: fold.scale(fold.Xte), classes: foldClasses, seed: 12345 + mi * 1000 + fi }, pool.task)
      elapsed += computeMs
      predictions.forEach((value, i) => { yPredAll.push(value); yTrueAll.push(fold.yte[i]); tested++ })
      doneWork += test.length
      onProgress?.(doneWork / totalWork * 100)
      await yieldFrame()
    }
    const metrics = computeMetrics(pool.task, yTrueAll, yPredAll)
    results.push({ name, accuracy: pool.task === 'regression' ? metrics.mae : metrics.accuracy, metrics, trainMs: elapsed, samples: tested, folds: foldCount })
  }
  results.sort(pool.task === 'regression' ? (a, b) => a.accuracy - b.accuracy : (a, b) => b.accuracy - a.accuracy)
  results.task = pool.task
  return results
}

function download(name, content, type = 'text/csv') { const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([content],{type})); a.download=name; a.click(); URL.revokeObjectURL(a.href) }

function App() {
  const [step, setStep] = useState(0), [started, setStarted] = useState(false), [dataset, setDataset] = useState(null), [target, setTarget] = useState(''), [prepared, setPrepared] = useState(null), [results, setResults] = useState(null), [error, setError] = useState(''), [uploadFiles, setUploadFiles] = useState([]), [busy, setBusy] = useState(null), [baseProfile, setBaseProfile] = useState(null), [designOpen, setDesignOpen] = useState(false)
  const activeRows = prepared || dataset?.rows || []
  const onFile = async file => {
    setError(''); if (!file) return
    if (!file.name.toLowerCase().endsWith('.csv')) return setError('For this MVP, upload a CSV file.')
    if (file.size > 15 * 1024 * 1024) return setError('CSV must be smaller than 15 MB for in-browser analysis.')
    try {
      const label = 'Reading and profiling your CSV'
      setBusy({ label, pct: 0 }); await yieldFrame()
      const { rows, columns } = parseCsv(await file.text())
      const prof = await profileAsync(rows, columns, pct => setBusy({ label, pct: Math.round(pct) }))
      setUploadFiles([{ id: crypto.randomUUID(), file, progress: 100 }]); setDataset({ name:file.name, rows, columns, size:file.size }); setBaseProfile(prof); setTarget(columns.at(-1)); setPrepared(null); setResults(null); setStep(1)
    } catch(e) { setError(e.message) } finally { setBusy(null) }
  }
  const prepare = async () => { const label = 'Cleaning duplicates and imputing missing values'; try { setBusy({ label, pct: 0 }); await yieldFrame(); setPrepared(await cleanRowsAsync(dataset.rows, dataset.columns, pct => setBusy({ label, pct: Math.round(pct) }))); setResults(null); setStep(2) } finally { setBusy(null) } }
  const run = async () => { try { setError(''); const cleanLabel = 'Preparing a clean copy for the benchmark'; const clean = prepared || await cleanRowsAsync(dataset.rows, dataset.columns, pct => setBusy({ label: cleanLabel, pct: Math.round(pct) })); setPrepared(clean); const label = 'Evaluating models with stratified cross-validation'; setBusy({ label, pct: 0 }); await yieldFrame(); setResults(await benchmarkAsync(clean, dataset.columns, target, pct => setBusy({ label, pct: Math.round(pct) }))); setStep(3) } catch(e) { setError(e.message) } finally { setBusy(null) } }
  const restart = () => { setStep(0); setStarted(true); setDataset(null); setTarget(''); setPrepared(null); setResults(null); setError(''); setUploadFiles([]); setBaseProfile(null) }
  const shownProfile = dataset && (prepared ? profile(prepared, dataset.columns) : (baseProfile || profile(dataset.rows, dataset.columns)))
  const maxStep = !dataset ? 0 : prepared ? 3 : 2
  const [library, setLibrary] = useState(null)
  useEffect(() => { let alive = true; fetch(`${import.meta.env.BASE_URL}datasets/index.json`).then(r => r.ok ? r.json() : null).then(j => { if (alive && j) setLibrary(j) }).catch(() => {}); return () => { alive = false } }, [])
  const [datasetTexts, setDatasetTexts] = useState({})
  const [dragActive, setDragActive] = useState(false)
  useEffect(() => {
    if (!library) return
    let alive = true
    Promise.all(library.datasets.map(async d => { const r = await fetch(`${import.meta.env.BASE_URL}datasets/${d.file}`); return [d.id, r.ok ? await r.text() : ''] }))
      .then(pairs => { if (alive) setDatasetTexts(Object.fromEntries(pairs.filter(([, t]) => t))) })
      .catch(() => {})
    return () => { alive = false }
  }, [library])
  const recommendation = useMemo(() => {
    if (!dataset || !library || !baseProfile) return null
    const rowsN = dataset.rows.length, cols = dataset.columns, feats = cols.filter(c => c !== target)
    const catRatio = feats.filter(c => baseProfile.columns.find(p => p.name === c)?.type === 'Category').length / Math.max(1, feats.length)
    const totalMissing = Object.values(baseProfile.missing || {}).reduce((a, b) => a + b, 0)
    const counts = {}
    dataset.rows.forEach(r => { const v = String(r[target] ?? '').trim(); if (v) counts[v] = (counts[v] || 0) + 1 })
    const shares = Object.values(counts).map(n => n / rowsN)
    const raw = [Math.log10(rowsN), feats.length, catRatio, totalMissing / (rowsN * cols.length), baseProfile.duplicateCount / rowsN, Math.log10(Math.max(2, Object.keys(counts).length)), shares.length ? Math.max(...shares) : 0]
    const { mean, std } = library.normalization
    const z = raw.map((v, i) => (v - mean[i]) / (std[i] || 1))
    const matches = library.datasets.map(ds => {
      const dist = Math.sqrt(ds.fingerprint.reduce((s, v, i) => s + (v - z[i]) ** 2, 0))
      return { name: ds.name, similarity: Math.round(1 / (1 + dist) * 100), bestModel: ds.bestModel }
    }).sort((a, b) => b.similarity - a.similarity).slice(0, 3)
    const votes = {}
    matches.forEach(m => { if (m.bestModel) votes[m.bestModel.name] = (votes[m.bestModel.name] || 0) + m.similarity })
    const suggested = Object.entries(votes).sort((a, b) => b[1] - a[1]).map(([n]) => n)
    return { matches, suggested, rows: rowsN, nFeatures: feats.length, task: inferTask(dataset.rows, dataset.columns, target) }
  }, [dataset, baseProfile, target, library])
  if (designOpen) return <main className="design-page"><header className="design-top"><a className="brand" href="#" onClick={e=>{e.preventDefault();setDesignOpen(false)}}><span className="brand-icon"><Database size={17}/></span>plain<span>data</span></a><StepwiseButton variant="ghost" icon={<ArrowLeft size={15}/>} onClick={()=>setDesignOpen(false)}>Back to overview</StepwiseButton></header><section className="design-hero"><span className="step-kicker">SYSTEM DESIGN</span><h1>How Plain Data works</h1><p>One page, no server: your CSV is parsed, profiled, cleaned and scored entirely in this browser tab.</p></section><section className="arch-diagram" aria-label="System architecture diagram"><div className="diagram-scroll"><svg viewBox="0 0 1120 984" role="img" aria-label="Plain Data architecture: upload, parse, profile, choose target, clean, task-based model pools, benchmark engine, results and downloads; offline library builder feeds the fingerprint index">
<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#7d9b6a"/></marker><marker id="arrDash" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#a3b18a"/></marker></defs>
<rect x="16" y="16" width="1088" height="840" rx="18" fill="#fdfefb" stroke="#dfe6d2"/>
<text x="38" y="44" fontSize="12" fontWeight="700" letterSpacing="2" fill="#93a584">IN THE BROWSER — REACT APP</text>
<rect x="16" y="876" width="1088" height="92" rx="18" fill="#fdfefb" stroke="#dfe6d2"/>
<text x="38" y="904" fontSize="12" fontWeight="700" letterSpacing="2" fill="#93a584">OFFLINE — BUILD TIME</text>
{/* side inputs */}
<g fontFamily="Manrope, sans-serif" textAnchor="middle">
<rect x="36" y="52" width="300" height="62" rx="12" fill="#fff" stroke="#cfd8c3"/>
<text x="186" y="80" fontSize="14" fontWeight="700" fill="#2f3b2a">Library dataset cards</text>
<text x="186" y="100" fontSize="11" fill="#7d8574">6 bundled CSVs in public/datasets/</text>
<rect x="784" y="120" width="300" height="66" rx="12" fill="#f7faf2" stroke="#cfd8c3" strokeDasharray="6 4"/>
<text x="934" y="149" fontSize="14" fontWeight="700" fill="#2f3b2a">Fingerprint index</text>
<text x="934" y="169" fontSize="11" fill="#7d8574">datasets/index.json — 6 fingerprints</text>
</g>
{/* main column boxes */}
<g fontFamily="Manrope, sans-serif" textAnchor="middle">
<rect x="420" y="52" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="76" fontSize="14" fontWeight="700" fill="#2f3b2a">1 · Upload a CSV</text>
<text x="562" y="95" fontSize="11" fill="#7d8574">Dropzone, file picker, or a library card</text>
<rect x="420" y="128" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="152" fontSize="14" fontWeight="700" fill="#2f3b2a">2 · Parse + guard</text>
<text x="562" y="171" fontSize="11" fill="#7d8574">PapaParse header mode · .csv · 15 MB max</text>
<rect x="420" y="204" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="228" fontSize="14" fontWeight="700" fill="#2f3b2a">3 · Profile the data</text>
<text x="562" y="247" fontSize="11" fill="#7d8574">Chunked scan: types, missing, duplicates</text>
<rect x="420" y="280" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="304" fontSize="14" fontWeight="700" fill="#2f3b2a">4 · Choose the target</text>
<text x="562" y="323" fontSize="11" fill="#7d8574">Outcome column held out of inputs</text>
<rect x="420" y="356" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="380" fontSize="14" fontWeight="700" fill="#2f3b2a">5 · Clean a copy</text>
<text x="562" y="399" fontSize="11" fill="#7d8574">Drop duplicates · median/mode fill</text>
<polygon points="562,434 712,474 562,514 412,474" fill="#f2f6ea" stroke="#93a584" strokeWidth="1.5"/>
<text x="562" y="470" fontSize="13" fontWeight="700" fill="#2f3b2a">Numeric target</text>
<text x="562" y="489" fontSize="13" fontWeight="700" fill="#2f3b2a">with many values?</text>
<rect x="210" y="538" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="350" y="562" fontSize="14" fontWeight="700" fill="#2f3b2a">Classification pool</text>
<text x="350" y="581" fontSize="11" fill="#7d8574">10 models · accuracy · stratified folds</text>
<rect x="630" y="538" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="770" y="562" fontSize="14" fontWeight="700" fill="#2f3b2a">Regression pool</text>
<text x="770" y="581" fontSize="11" fill="#7d8574">5 models · MAE · plain K-fold</text>
<rect x="420" y="616" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="640" fontSize="14" fontWeight="700" fill="#2f3b2a">Benchmark engine</text>
<text x="562" y="659" fontSize="11" fill="#7d8574">src/models.js · encode + scale in-fold</text>
<rect x="420" y="692" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="716" fontSize="14" fontWeight="700" fill="#2f3b2a">Ranked results</text>
<text x="562" y="735" fontSize="11" fill="#7d8574">Scores + fingerprint recommendation</text>
<rect x="420" y="768" width="280" height="54" rx="12" fill="#fff" stroke="#b9c9a9" strokeWidth="1.5"/>
<text x="562" y="792" fontSize="14" fontWeight="700" fill="#2f3b2a">Downloads</text>
<text x="562" y="811" fontSize="11" fill="#7d8574">Cleaned CSV (Step 3) · scores CSV (Step 4)</text>
</g>
{/* bottom lane boxes */}
<g fontFamily="Manrope, sans-serif" textAnchor="middle">
<rect x="210" y="896" width="280" height="54" rx="12" fill="#fff" stroke="#cfd8c3"/>
<text x="350" y="920" fontSize="14" fontWeight="700" fill="#2f3b2a">build-library.mjs</text>
<text x="350" y="939" fontSize="11" fill="#7d8574">Profiles + benchmarks all 6 datasets</text>
<rect x="630" y="896" width="280" height="54" rx="12" fill="#fff" stroke="#cfd8c3"/>
<text x="770" y="920" fontSize="14" fontWeight="700" fill="#2f3b2a">datasets/index.json</text>
<text x="770" y="939" fontSize="11" fill="#7d8574">Fingerprints + winning model each</text>
</g>
{/* arrows: main column */}
<g stroke="#7d9b6a" strokeWidth="2" fill="none">
<path d="M562,106 L562,124" markerEnd="url(#arr)"/>
<path d="M562,182 L562,200" markerEnd="url(#arr)"/>
<path d="M562,258 L562,276" markerEnd="url(#arr)"/>
<path d="M562,334 L562,352" markerEnd="url(#arr)"/>
<path d="M562,410 L562,430" markerEnd="url(#arr)"/>
<path d="M562,514 L562,526 L350,526 L350,534" markerEnd="url(#arr)"/>
<path d="M562,526 L770,526 L770,534" markerEnd="url(#arr)"/>
<path d="M350,592 L500,612" markerEnd="url(#arr)"/>
<path d="M770,592 L620,612" markerEnd="url(#arr)"/>
<path d="M562,670 L562,688" markerEnd="url(#arr)"/>
<path d="M562,746 L562,764" markerEnd="url(#arr)"/>
<path d="M336,83 L416,83" markerEnd="url(#arr)"/>
<path d="M490,923 L626,923" markerEnd="url(#arr)"/>
</g>
{/* routed arrows */}
<g stroke="#7d9b6a" strokeWidth="2" fill="none">
<path d="M420,383 L84,383 L84,795 L416,795" markerEnd="url(#arr)"/>
</g>
<g stroke="#a3b18a" strokeWidth="2" fill="none" strokeDasharray="6 4">
<path d="M934,186 L934,719 L704,719" markerEnd="url(#arrDash)"/>
<path d="M910,923 L1052,923 L1052,190" markerEnd="url(#arrDash)"/>
</g>
<g fontFamily="Manrope, sans-serif" fontSize="11" fill="#7d8574">
<text x="572" y="120">rows</text>
<text x="572" y="196">profile</text>
<text x="572" y="272">target</text>
<text x="572" y="348">raw data</text>
<text x="100" y="375">clean copy</text>
<text x="540" y="521" textAnchor="end">No</text>
<text x="584" y="521">Yes</text>
<text x="806" y="712">closest matches</text>
</g>
</svg></div></section><p className="arch-note"><span className="live-dot"/> No server anywhere in this flow. Close the tab and the data is gone. The sample dataset is a static file served next to this page; your own files are never uploaded.</p><section className="design-cards"><div className="design-card"><span>WHY CHUNKED WORK?</span><strong>The page never freezes</strong><p>Profiling, cleaning and scoring run in small slices and report the real percent finished after each slice. Bigger files simply take longer, and the bar you see is the work itself, not a timer.</p></div><div className="design-card"><span>THE TARGET STAYS OUT</span><strong>No peeking at the answer</strong><p>The column you choose is held out from the model inputs. Numbers stay numbers, categories become indices, and every row is tested exactly once across the five folds, so scores are comparable.</p></div><div className="design-card"><span>PRIVACY BY DESIGN</span><strong>Local only, by default</strong><p>There is no account and no backend. Parsing, cleaning and training all run on this device, which also means very large files are limited by browser memory and the 15 MB guard.</p></div><div className="design-card"><span>KNOWN LIMITS</span><strong>Honest edges of this MVP</strong><p>CSV only, at least 12 rows, at least 2 rows per class. Imputation is fitted on the full dataset before cross-validation, and there is no leakage or outlier detection. Fingerprints are structural only; landmark features are future work.</p></div><div className="design-card"><span>IF WE EXTEND IT</span><strong>Natural next steps</strong><p>The fingerprint index is built: six real datasets are profiled and benchmarked by scripts/build-library.mjs, and Step 4 already matches you against them. Next: landmark scores inside the fingerprint, hyperparameter tuning, and a fitted-pipeline export.</p></div><div className="design-card"><span>SAMPLE DATA</span><strong>A real public dataset</strong><p>The demo loads the UCI Wine Quality dataset (white wines, 4,898 rows). It really contains 741 duplicate rows, and 600 cells were blanked in a few numeric columns so the cleaning step shows genuine dedupe and imputation work.</p></div></section><section className="library-section"><span className="step-kicker">DATASET LIBRARY</span><h2>Indexed datasets and their winning models</h2>{library ? <div className="library-list">{library.datasets.map(d=><div className="library-row" key={d.id}><div><strong>{d.name}</strong><span>{d.rows.toLocaleString()} rows · {d.columns} cols · target {d.target} · {d.source}</span></div><span className="library-best">{d.bestModel?`${d.bestModel.name} · ${d.bestModel.accuracy.toFixed(1)}%${d.bestModel.metrics?.f1 !== undefined ? ` acc · F1 ${d.bestModel.metrics.f1.toFixed(1)}` : ''}`:'—'}</span></div>)}</div> : <p className="library-note">Loading the dataset index…</p>}<p className="library-note">Each dataset is profiled into a fingerprint (size, shape, missing and duplicate rates, class balance) by scripts/build-library.mjs, which also benchmarks the same three baselines the app uses. In Step 4, your dataset fingerprint is matched against this index to suggest a model order. Cross-validation on your own data still makes the final pick.</p></section><section className="design-cta"><h2>See it run on the wine data</h2><StepwiseButton variant="solid" size="lg" className={`${PRIMARY_BG} min-w-[190px]`} icon={<ArrowRight size={16}/>} iconPosition="right" onClick={()=>{setDesignOpen(false); setStarted(true); setStep(0)}}>Analyze a dataset</StepwiseButton></section><footer><span>Plain data analysis, no pretend AI claims.</span><span>Dataset: UCI Wine Quality (Cortez et al.)</span></footer></main>
  if (!started) return <main className="landing"><header className="landing-top"><a className="brand" href="#"><span className="brand-icon"><Database size={17}/></span>plain<span>data</span></a><div className="landing-top-actions"><StepwiseButton variant="ghost" icon={<Network size={15}/>} onClick={()=>setDesignOpen(true)}>System design</StepwiseButton><StepwiseButton variant="outline" icon={<ArrowRight size={15}/>} iconPosition="right" onClick={()=>setStarted(true)}>Open workspace</StepwiseButton></div></header><section className="landing-hero"><div className="hero-copy"><div className="eyebrow"><Sparkles size={14}/> A PRACTICAL ML WORKBENCH</div><h1>Better data.<br/><i>Clearer decisions.</i></h1><p>Turn a raw CSV into a dataset you understand. Check what’s missing, clean up common issues, and compare baseline models in a guided workflow.</p><div className="hero-actions"><StepwiseButton variant="solid" size="lg" className={`${PRIMARY_BG} min-w-[190px]`} icon={<ArrowRight size={16}/>} iconPosition="right" onClick={()=>{setStarted(true); setStep(0)}}>Analyze a dataset</StepwiseButton></div><div className="trust-line"><span><Check size={13}/> Runs in your browser</span><span><Check size={13}/> No account needed</span><span><Check size={13}/> Original stays untouched</span></div></div><div className="hero-visual"><div className="visual-top"><span>DATASET CHECKUP</span><span className="live-dot"/></div><div className="visual-file"><span className="visual-file-icon"><FileSpreadsheet size={19}/></span><div><strong>wine-quality-white.csv</strong><small>4,898 rows · 12 columns</small></div><Chip color="success" variant="soft">Ready to inspect</Chip></div><div className="visual-rule"/><div className="visual-stat-grid"><div><span>Missing values</span><strong>600 <small>cells</small></strong><i className="bars"><b/><b/><b/><b/><b/><b/><b/><b/></i></div><div><span>Duplicate rows</span><strong>741 <small>found</small></strong><i className="bars alt"><b/><b/><b/><b/><b/><b/><b/><b/></i></div></div><div className="visual-result"><div className="visual-result-icon"><Gauge size={16}/></div><div><small>BASELINE COMPARISON</small><strong>10 models · cross-validated</strong></div><span>→</span></div><div className="visual-caption">A clear process, with the work shown at each step.</div></div></section><section className="landing-process"><div><span className="step-kicker">A SIMPLE FOUR-STEP FLOW</span><h2>Know what happens to your data.</h2></div><div className="landing-step-grid">{steps.map((label,i)=><div className="landing-step" key={label}><span>0{i+1}</span><strong>{['Upload a CSV','Inspect quality','Prepare a clean copy','Compare models'][i]}</strong><small>{['Choose a file or explore with sample data.','See column types, missing cells, and duplicates.','Apply transparent, reversible cleaning rules.','Review simple model scores and export results.'][i]}</small></div>)}</div></section><footer><span>Plain data analysis, no pretend AI claims.</span><span>CSV · browser-side · no account</span></footer></main>
  return <main className="app workspace-app"><header className="top"><a className="brand" href="#" onClick={e=>{e.preventDefault();setStarted(false)}}><span className="brand-icon"><Database size={17}/></span>plain<span>data</span></a><div className="top-note"><span className="live-dot"/>Private, in-browser analysis</div><StepwiseButton variant="ghost" size="sm" icon={<Network size={14}/>} onClick={()=>setDesignOpen(true)}>System design</StepwiseButton><StepwiseButton variant="ghost" size="sm" iconOnly icon={<CircleHelp size={16}/>} aria-label="Your file stays in this browser" title="Your file stays in this browser"/></header>
    <div className="workspace-layout"><aside className="stage-sidebar"><span className="sidebar-label">YOUR WORKFLOW</span><h2>Dataset<br/>checkup</h2><p>Four clear steps from CSV to useful signal.</p><nav aria-label="Analysis stages">{steps.map((label,i)=><StepwiseButton key={label} fullWidth size="lg" contentAlign="start" style={{paddingLeft:8,paddingRight:8}} variant={i===step?'soft':'ghost'} className={`${i===step?'bg-[#e3edd9]':''} stage-btn`} onClick={()=>i<=maxStep&&setStep(i)} aria-disabled={i>maxStep} aria-current={i===step?'step':undefined}><span className="flex w-full items-center gap-3"><span className={`stage-badge ${i===step?'is-current':''} ${i<maxStep&&i!==step?'is-done':''}`}>{i<maxStep&&i!==step?<Check size={13}/>:<span>{`0${i+1}`}</span>}</span><span className="stage-label">{['Upload data','Inspect quality','Prepare dataset','Benchmark models'][i]}</span>{i===step&&<ChevronRight size={15} className="stage-chevron"/>}</span></StepwiseButton>)}</nav><StepwiseButton variant="ghost" size="sm" style={{marginTop:14}} icon={<ArrowLeft size={14}/>} onClick={()=>setStarted(false)}>Back to overview</StepwiseButton></aside><div className="workspace-content">
    {busy&&<section className="busy-panel" role="status"><div className="busy-orbit"><span/><span/><span/></div><strong>{busy.label}</strong><p>Working on your data locally. Larger datasets may take a few seconds.</p><div className="busy-progress"><Progress color="success" value={busy.pct} showValue aria-label={busy.label}/></div></section>}{error&&<div className="error"><span><strong>Couldn’t continue.</strong> {error}</span><StepwiseButton variant="ghost" size="sm" iconOnly icon={<X size={15}/>} aria-label="Dismiss error" onClick={()=>setError('')}/></div>}
    {step===0&&<section className={`panel upload-panel${dragActive ? ' is-drop-target' : ''}`} onDragOver={e => { if ([...e.dataTransfer.types].includes('application/x-plain-data-dataset')) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; setDragActive(true) } }} onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget)) setDragActive(false) }} onDrop={e => { const id = e.dataTransfer.getData('application/x-plain-data-dataset'); setDragActive(false); if (!id || e.dataTransfer.files.length) return; const ds = library?.datasets.find(d => d.id === id), text = datasetTexts[id]; if (ds && text) onFile(new File([text], ds.file, { type: 'text/csv' })) }}><div className="panel-head"><div><span className="step-kicker">STEP 01 · CHOOSE DATA</span><h2>Bring a dataset into focus</h2><p>Start with a labeled CSV containing rows of examples and a column to predict.</p></div><Chip color="success" variant="soft" dot>Private by default</Chip></div><FileUploader accept=".csv,text/csv" multiple={false} maxMB={15} files={uploadFiles} onFiles={files=>onFile(files[0])} onRemove={()=>restart()} color="#dce8cf"/><div className="dataset-shelf"><div className="dataset-shelf-head"><strong>Or drag a library dataset straight in</strong></div><div className="dataset-grid">{library ? library.datasets.map(d => { const ready = !!datasetTexts[d.id]; return <div key={d.id} className={`dataset-card${ready ? ' is-ready' : ''}`} draggable={ready} title={ready ? 'Drag to the upload box above' : 'Loading…'} onDragStart={e => { const text = datasetTexts[d.id]; if (!text) return; e.dataTransfer.setData('application/x-plain-data-dataset', d.id); try { e.dataTransfer.items.add(new File([text], d.file, { type: 'text/csv' })) } catch {} e.dataTransfer.effectAllowed = 'copy' }} onClick={() => { const text = datasetTexts[d.id]; if (text) onFile(new File([text], d.file, { type: 'text/csv' })) }}><span className="dataset-card-icon"><FileSpreadsheet size={16}/></span><span className="dataset-card-main"><strong>{d.name}</strong></span></div> }) : <p className="dataset-shelf-loading">Loading library datasets…</p>}</div></div></section>}
    {dataset&&step===1&&<><section className="panel data-panel"><div className="panel-head"><div><span className="step-kicker">{step===1?'STEP 02':'DATASET'}</span><h2>{step===1?'First, get the lay of the land':'Your dataset'}</h2><p>Check the shape and quality before choosing what to do next.</p></div><StepwiseButton variant="outline" icon={<RotateCcw size={14}/>} onClick={restart}>Start over</StepwiseButton></div><div className="file-chip"><FileSpreadsheet size={17}/><strong>{dataset.name}</strong><span>{(dataset.size/1024).toFixed(1)} KB</span><span className="local-label"><span className="live-dot"/> Local only</span></div><div className="metrics"><div><span>Rows</span><strong>{activeRows.length.toLocaleString()}</strong></div><div><span>Columns</span><strong>{dataset.columns.length}</strong></div><div><span>Duplicate rows</span><strong>{shownProfile?.duplicateCount}</strong></div><div><span>Missing cells</span><strong>{Object.values(shownProfile?.missing||{}).reduce((a,b)=>a+b,0)}</strong></div></div><div className="table-wrap"><table><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Distinct</th><th>Sample</th></tr></thead><tbody>{shownProfile?.columns.map(c=><tr key={c.name}><td>{c.name}</td><td><span className="type-pill">{c.type}</span></td><td className={c.missing?'warn':''}>{c.missing}</td><td>{c.unique}</td><td className="sample">{String(activeRows.find(r=>String(r[c.name]||'').trim())?.[c.name]??'—').slice(0,32)}</td></tr>)}</tbody></table></div>
      {step===1&&<div className="target-row"><div><strong>Choose the outcome to predict</strong><span>This column is held out from the model inputs. For example: churn, passed, or disease_label.</span></div><Select className="target-select" options={dataset.columns.map(c=>({value:c,label:c}))} value={target} onChange={setTarget} placeholder="Choose a column"/></div>}
      {step===1&&<div className="actions"><span>Quick checks run locally; no upload or account.</span><StepwiseButton variant="solid" className={PRIMARY_BG} icon={<ArrowRight size={15}/>} iconPosition="right" onClick={()=>setStep(2)}>Continue to preparation</StepwiseButton></div>}
    </section></>}
    {dataset&&step===2&&<section className="panel prep-panel"><div className="panel-head"><div><span className="step-kicker">STEP 03</span><h2>Prepare a clean copy</h2><p>We’ll work on a copy and show each change in plain language.</p></div></div><div className="recipe"><div className="recipe-icon"><Sparkles size={17}/></div><div><strong>Drop exact duplicates</strong><p>Rows identical across all columns are removed. {baseProfile?.duplicateCount ?? 0} duplicate{(baseProfile?.duplicateCount ?? 0)===1?'':'s'} found.</p></div><span className="recipe-check"><Check size={14}/></span></div><div className="recipe"><div className="recipe-icon"><Gauge size={17}/></div><div><strong>Fill missing values</strong><p>Numeric columns use the median; categories use the most common value. Decisions are based only on this dataset.</p></div><span className="recipe-check"><Check size={14}/></span></div>{prepared&&<div className="notice"><Check size={15}/> Clean copy ready: {prepared.length} rows, {dataset.rows.length-prepared.length} exact duplicates removed. Missing cells are imputed from column medians or most common values.</div>}<div className="notice"><CircleHelp size={15}/> This simple baseline doesn’t detect mislabeled rows, outliers, or data leakage. Review your data before using a model in production.</div><div className="actions"><span>Original file is never overwritten.</span><div className="flex">{prepared&&<StepwiseButton variant="outline" icon={<ArrowDownToLine size={15}/>} onClick={()=>download(`${dataset.name.replace(/\.csv$/i,'')}-cleaned.csv`,Papa.unparse(prepared))}>Download cleaned CSV</StepwiseButton>}<StepwiseButton variant="solid" className={PRIMARY_BG} icon={<ArrowRight size={15}/>} iconPosition="right" onClick={prepared?run:prepare}>{prepared?'Run benchmark':'Prepare a clean copy'}</StepwiseButton></div></div></section>}
    {dataset&&step===3&&<section className="panel result-panel"><div className="panel-head"><div><span className="step-kicker">STEP 04</span><h2>Compare baseline models</h2><p>{results ? `${results[0].folds}-fold stratified cross-validation; every row is tested once. Treat tiny datasets as an early signal.` : 'Run the comparison to score each model on the same folds.'}</p></div><StepwiseButton variant="outline" icon={<RotateCcw size={14}/>} onClick={run}>{results ? 'Run again' : 'Run benchmark'}</StepwiseButton></div>{recommendation&&<div className="recommend-card"><div className="recommend-head"><span className="step-kicker">MODEL RECOMMENDATION</span><span className="recommend-top">Closest match: {recommendation.matches[0]?.name} · {recommendation.matches[0]?.similarity}% similar</span></div><p>Your data fingerprint ({recommendation.rows.toLocaleString()} rows · {recommendation.nFeatures} features) is closest to the indexed datasets below. {recommendation.task === 'regression' ? <>This is a regression target, so the benchmark runs regressors (mean, ridge, kNN, tree, forest) scored by MAE. The library winners are classifiers and are not applied here.</> : <>Models that won there, in suggested order: <strong>{recommendation.suggested.join(' → ')}</strong>. The suggestion orders the shortlist — cross-validation on your data still picks the winner.</>}</p><div className="recommend-matches">{recommendation.matches.map(m=><span className="recommend-match" key={m.name}>{m.name} · {m.similarity}%{m.bestModel?` · best: ${m.bestModel.name} (${m.bestModel.accuracy.toFixed(1)}%)`:''}</span>)}</div></div>}{!results&&<div className="notice"><CircleHelp size={15}/> Benchmark not run yet. Press Run benchmark above to score the models on this clean copy.</div>}<div className="result-list">{results?.map((r,i)=><div className="result" key={r.name}><div className={`rank ${i===0?'winner':''}`}>{i===0?<Check size={14}/>:`0${i+1}`}</div><div className="result-name"><strong>{r.name}</strong><span>{r.folds}-fold validation · {r.samples} predictions</span><span>{results.task === 'regression' ? `RMSE ${r.metrics.rmse.toFixed(2)} · R² ${r.metrics.r2.toFixed(2)}` : `Precision ${r.metrics.precision.toFixed(1)} · Recall ${r.metrics.recall.toFixed(1)} · F1 ${r.metrics.f1.toFixed(1)} · Balanced acc ${r.metrics.balancedAccuracy.toFixed(1)}`}</span></div><div className="result-score"><strong>{results.task === 'regression' ? r.accuracy.toFixed(2) : `${r.accuracy.toFixed(1)}%`}</strong><span>{results.task === 'regression' ? 'MAE' : 'accuracy'}</span></div><div className="result-time"><strong>{r.trainMs.toFixed(1)} ms</strong><span>compute time</span></div></div>)}</div><div className="notice"><CircleHelp size={15}/> The target is kept out of model features. Categories are encoded, and features are standardised inside each training fold for distance and linear models; trees use raw values. Hyperparameter tuning and leakage detection are out of scope for this MVP.</div><div className="actions"><span/><StepwiseButton variant="solid" className={PRIMARY_BG} disabled={!results} icon={<ArrowDownToLine size={15}/>} onClick={()=>download('benchmark-results.csv',Papa.unparse((results||[]).map(r => results.task === 'regression' ? { name: r.name, mae: r.metrics.mae, rmse: r.metrics.rmse, r2: r.metrics.r2, trainMs: r.trainMs, samples: r.samples, folds: r.folds } : { name: r.name, accuracy: r.metrics.accuracy, precision: r.metrics.precision, recall: r.metrics.recall, f1: r.metrics.f1, balancedAccuracy: r.metrics.balancedAccuracy, trainMs: r.trainMs, samples: r.samples, folds: r.folds })))}>Export scores</StepwiseButton></div></section>}
    </div></div>
  </main>
}
export default App
