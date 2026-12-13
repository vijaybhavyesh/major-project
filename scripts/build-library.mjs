// Builds public/datasets/index.json: the dataset library used by the
// in-app recommender. For each bundled CSV it computes a structural
// fingerprint (size, shape, missing/duplication rates, class balance)
// and runs the same cleaning + cross-validation benchmark the app uses,
// so every entry knows which baseline model wins on it.
// Run: node scripts/build-library.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import Papa from 'papaparse'
import { computeMetrics, kFolds, modelPool, prepareFold, runModel, stratifiedFolds } from '../src/models.js'

const LIBRARY = [
  { id: 'wine-white', file: 'wine-quality-white.csv', name: 'Wine Quality (white)', source: 'UCI ML Repository', target: 'quality' },
  { id: 'wine-red', file: 'wine-quality-red.csv', name: 'Wine Quality (red)', source: 'UCI ML Repository', target: 'quality' },
  { id: 'titanic', file: 'titanic.csv', name: 'Titanic passengers', source: 'Seaborn (original Titanic data)', target: 'survived' },
  { id: 'penguins', file: 'penguins.csv', name: 'Palmer Penguins', source: 'Seaborn (Palmer Station LTER)', target: 'species' },
  { id: 'iris', file: 'iris.csv', name: 'Iris flowers', source: 'UCI ML Repository (Fisher)', target: 'species' },
  { id: 'pima', file: 'pima-diabetes.csv', name: 'Pima diabetes', source: 'UCI ML Repository (NIDDK)', target: 'diabetes' },
]
const FEATURE_NAMES = ['logRows', 'nFeatures', 'categoricalRatio', 'missingRate', 'duplicateRate', 'logTargetCard', 'maxClassShare']

function parse(file) {
  const parsed = Papa.parse(readFileSync(new URL(`../public/datasets/${file}`, import.meta.url), 'utf8'), { header: true, skipEmptyLines: true })
  const rows = parsed.data.filter(r => Object.values(r).some(v => String(v).trim()))
  return { rows, columns: parsed.meta.fields }
}

function profile(rows, columns) {
  const missing = Object.fromEntries(columns.map(c => [c, rows.filter(r => String(r[c] ?? '').trim() === '').length]))
  const duplicateCount = rows.length - new Set(rows.map(r => JSON.stringify(columns.map(c => r[c] ?? '')))).size
  const cols = columns.map(name => {
    const vals = rows.map(r => String(r[name] ?? '').trim()).filter(Boolean)
    const numeric = vals.length > 0 && vals.every(v => Number.isFinite(Number(v)))
    return { name, type: numeric ? 'Numeric' : 'Category', missing: missing[name], unique: new Set(vals).size }
  })
  return { missing, duplicateCount, cols }
}

function clean(rows, columns) {
  const unique = [...new Map(rows.map(r => [JSON.stringify(columns.map(c => r[c] ?? '')), r])).values()]
  const medians = {}, modes = {}
  columns.forEach(c => {
    const vals = unique.map(r => String(r[c] ?? '').trim()).filter(Boolean)
    const nums = vals.map(Number).filter(Number.isFinite)
    if (vals.length && nums.length === vals.length) { nums.sort((a, b) => a - b); medians[c] = nums[Math.floor(nums.length / 2)] }
    else if (vals.length) modes[c] = vals.sort((a, b) => vals.filter(x => x === b).length - vals.filter(x => x === a).length)[0]
  })
  return unique.map(r => Object.fromEntries(columns.map(c => [c, String(r[c] ?? '').trim() ? r[c] : String(medians[c] ?? modes[c] ?? '')])))
}

function benchmark(rows, columns, target) {
  const y = rows.map(r => String(r[target]))
  const pool = modelPool(rows, columns, target)
  let foldCount = 5
  if (pool.task === 'classification') {
    const classes = [...new Set(y)]
    foldCount = Math.min(5, Math.min(...classes.map(l => y.filter(v => v === l).length)))
    if (foldCount < 2) return null
  }
  const folds = pool.task === 'regression' ? kFolds(y.length, foldCount) : stratifiedFolds(y, foldCount)
  const results = pool.names.map((name, mi) => {
    let tested = 0
    const yTrueAll = [], yPredAll = []
    folds.forEach((test, fi) => {
      const testSet = new Set(test)
      const train = y.map((_, i) => i).filter(i => !testSet.has(i))
      const fold = prepareFold(rows, columns, target, train, test)
      const foldClasses = [...new Set(fold.ytr)].sort()
      const { predictions } = runModel(name, { Xtr: fold.Xtr, ytr: fold.ytr, Xte: fold.Xte, scaleXtr: fold.scale(fold.Xtr), scaleXte: fold.scale(fold.Xte), classes: foldClasses, seed: 12345 + mi * 1000 + fi }, pool.task)
      predictions.forEach((v, i) => { yPredAll.push(v); yTrueAll.push(fold.yte[i]); tested++ })
    })
    const metrics = computeMetrics(pool.task, yTrueAll, yPredAll)
    return { name, accuracy: pool.task === 'regression' ? metrics.mae : metrics.accuracy, metrics }
  })
  return results.sort(pool.task === 'regression' ? (a, b) => a.accuracy - b.accuracy : (a, b) => b.accuracy - a.accuracy)
}

const entries = []
for (const ds of LIBRARY) {
  const { rows, columns } = parse(ds.file)
  const prof = profile(rows, columns)
  const features = columns.filter(c => c !== ds.target)
  const catRatio = prof.cols.filter(c => c.name !== ds.target && c.type === 'Category').length / features.length
  const totalMissing = Object.values(prof.missing).reduce((a, b) => a + b, 0)
  const targetCounts = {}
  rows.forEach(r => { const v = String(r[ds.target] ?? '').trim(); if (v) targetCounts[v] = (targetCounts[v] || 0) + 1 })
  const shares = Object.values(targetCounts).map(n => n / rows.length)
  const raw = {
    logRows: Math.log10(rows.length),
    nFeatures: features.length,
    categoricalRatio: catRatio,
    missingRate: totalMissing / (rows.length * columns.length),
    duplicateRate: prof.duplicateCount / rows.length,
    logTargetCard: Math.log10(Math.max(2, Object.keys(targetCounts).length)),
    maxClassShare: Math.max(...shares),
  }
  const results = benchmark(clean(rows, columns), columns, ds.target)
  entries.push({
    id: ds.id, name: ds.name, file: ds.file, source: ds.source, target: ds.target,
    rows: rows.length, columns: columns.length, features: raw,
    fingerprint: null,
    results, bestModel: results?.[0] ?? null,
  })
  console.log(ds.id, rows.length + ' rows', '| best:', results?.[0] ? `${results[0].name} ${results[0].accuracy.toFixed(1)}%` : 'n/a')
}

const mean = FEATURE_NAMES.map(name => entries.reduce((s, e) => s + e.features[name], 0) / entries.length)
const std = FEATURE_NAMES.map((name, i) => {
  const variance = entries.reduce((s, e) => s + (e.features[name] - mean[i]) ** 2, 0) / entries.length
  return Math.sqrt(variance) || 1
})
entries.forEach(e => { e.fingerprint = FEATURE_NAMES.map((name, i) => (e.features[name] - mean[i]) / std[i]) })

const index = { generatedBy: 'scripts/build-library.mjs', featureNames: FEATURE_NAMES, normalization: { mean, std }, datasets: entries }
writeFileSync(new URL('../public/datasets/index.json', import.meta.url), JSON.stringify(index, null, 2) + '\n')
console.log('wrote public/datasets/index.json with', entries.length, 'datasets')
