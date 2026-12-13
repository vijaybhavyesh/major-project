// Shared benchmark engine: encoding, scaling and 10 baseline models.
// Used identically by the browser app (src/App.jsx) and the offline
// library builder (scripts/build-library.mjs), so index scores and
// in-app scores are computed by the same code.
//
// Leakage rules: category encoders and feature scaling are fitted on
// the training fold only (prepareFold). Cleaning (dedupe/impute) still
// happens before cross-validation in the app pipeline; see README.

export function mulberry32(seed) {
  return function () {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed)
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t
    return ((t ^ t >>> 14) >>> 0) / 4294967296
  }
}

export function stratifiedFolds(y, foldCount = 5) {
  const grouped = new Map()
  y.forEach((label, index) => grouped.set(label, [...(grouped.get(label) || []), index]))
  const folds = Array.from({ length: foldCount }, () => [])
  for (const indices of grouped.values()) indices.forEach((index, i) => folds[i % foldCount].push(index))
  return folds
}

// Encode features (numeric as numbers, categories as train-fitted indices,
// unseen categories as -1) and compute train-only scaling stats.
export function prepareFold(rows, columns, target, trainIdx, testIdx) {
  const features = columns.filter(c => c !== target)
  const encoders = {}
  features.forEach(c => {
    const vals = trainIdx.map(i => String(rows[i][c]))
    encoders[c] = vals.every(v => Number.isFinite(Number(v))) ? null : [...new Set(vals)].sort()
  })
  const encodeRow = r => features.map(c => {
    if (!encoders[c]) return Number(r[c])
    const ix = encoders[c].indexOf(String(r[c]))
    return ix < 0 ? -1 : ix
  })
  const Xtr = trainIdx.map(i => encodeRow(rows[i]))
  const Xte = testIdx.map(i => encodeRow(rows[i]))
  const ytr = trainIdx.map(i => String(rows[i][target]))
  const yte = testIdx.map(i => String(rows[i][target]))
  const F = features.length
  const mean = new Array(F).fill(0), std = new Array(F).fill(1)
  for (let j = 0; j < F; j++) {
    let s = 0; Xtr.forEach(r => { s += r[j] })
    mean[j] = Xtr.length ? s / Xtr.length : 0
    let v = 0; Xtr.forEach(r => { v += (r[j] - mean[j]) ** 2 })
    std[j] = Math.sqrt(v / Math.max(1, Xtr.length)) || 1
  }
  const scale = X => X.map(r => r.map((v, j) => (v - mean[j]) / std[j]))
  return { Xtr, Xte, ytr, yte, scale }
}

const classIndexOf = classes => Object.fromEntries(classes.map((c, i) => [c, i]))

function majorityLabel(y, classes) {
  let best = classes[0], bestN = -1
  classes.forEach(c => { const n = y.filter(v => v === c).length; if (n > bestN) { bestN = n; best = c } })
  return best
}

function knnPredict(Xtr, ytr, Xte, k) {
  return Xte.map(point => {
    const best = []
    for (let i = 0; i < Xtr.length; i++) {
      const row = Xtr[i]
      let d = 0
      for (let j = 0; j < row.length; j++) { const diff = row[j] - point[j]; d += diff * diff }
      if (best.length < k) { best.push({ label: ytr[i], d, i }); best.sort((a, b) => a.d - b.d || a.i - b.i) }
      else {
        const last = best[best.length - 1]
        if (d < last.d || (d === last.d && i < last.i)) { best[best.length - 1] = { label: ytr[i], d, i }; best.sort((a, b) => a.d - b.d || a.i - b.i) }
      }
    }
    const votes = new Map()
    best.forEach(({ label }) => votes.set(label, (votes.get(label) || 0) + 1))
    return [...votes].sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])))[0][0]
  })
}

function centroidPredict(Xtr, ytr, Xte, classes) {
  const sums = Object.fromEntries(classes.map(c => [c, new Array(Xtr[0]?.length || 0).fill(0)]))
  const counts = Object.fromEntries(classes.map(c => [c, 0]))
  Xtr.forEach((row, i) => { counts[ytr[i]]++; row.forEach((v, j) => { sums[ytr[i]][j] += v }) })
  const centers = classes.map(c => sums[c].map(v => counts[c] ? v / counts[c] : 0))
  return Xte.map(point => {
    let best = classes[0], bestD = Infinity
    centers.forEach((center, ci) => {
      let d = 0
      for (let j = 0; j < center.length; j++) { const diff = point[j] - center[j]; d += diff * diff }
      if (d < bestD) { bestD = d; best = classes[ci] }
    })
    return best
  })
}

function gaussianNbPredict(Xtr, ytr, Xte, classes) {
  const F = Xtr[0]?.length || 0
  const stats = {}
  classes.forEach(c => {
    const rowsC = Xtr.filter((_, i) => ytr[i] === c)
    const mean = [], variance = []
    for (let j = 0; j < F; j++) {
      const m = rowsC.reduce((s, r) => s + r[j], 0) / Math.max(1, rowsC.length)
      mean.push(m)
      variance.push(Math.max(1e-9, rowsC.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Math.max(1, rowsC.length)))
    }
    stats[c] = { mean, variance, prior: rowsC.length / Xtr.length }
  })
  return Xte.map(point => {
    let best = classes[0], bestScore = -Infinity
    classes.forEach(c => {
      const s = stats[c]
      let score = Math.log(s.prior || 1e-12)
      for (let j = 0; j < F; j++) {
        const v = s.variance[j]
        score += -0.5 * Math.log(2 * Math.PI * v) - ((point[j] - s.mean[j]) ** 2) / (2 * v)
      }
      if (score > bestScore) { bestScore = score; best = c }
    })
    return best
  })
}

function shuffled(idx, rng) {
  const a = [...idx]
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] }
  return a
}

function logisticPredict(Xtr, ytr, Xte, classes, seed) {
  const C = classes.length, F = Xtr[0]?.length || 0, ci = classIndexOf(classes)
  const W = Array.from({ length: C }, () => new Array(F + 1).fill(0))
  const rng = mulberry32(seed)
  const idx = Xtr.map((_, i) => i)
  for (let epoch = 0; epoch < 50; epoch++) {
    const lr = 0.15 / (1 + epoch * 0.05)
    for (const i of shuffled(idx, rng)) {
      const x = Xtr[i]
      const scores = W.map(w => { let s = w[F]; for (let j = 0; j < F; j++) s += w[j] * x[j]; return s })
      const m = Math.max(...scores)
      const ex = scores.map(s => Math.exp(s - m)), sum = ex.reduce((a, b) => a + b, 0)
      for (let c = 0; c < C; c++) {
        const g = ex[c] / sum - (c === ci[ytr[i]] ? 1 : 0)
        const w = W[c]
        for (let j = 0; j < F; j++) w[j] -= lr * (g * x[j] + 0.0001 * w[j])
        w[F] -= lr * g
      }
    }
  }
  return Xte.map(point => {
    let best = 0, bestScore = -Infinity
    W.forEach((w, c) => {
      let s = w[F]; for (let j = 0; j < F; j++) s += w[j] * point[j]
      if (s > bestScore) { bestScore = s; best = c }
    })
    return classes[best]
  })
}

function svmPredict(Xtr, ytr, Xte, classes, seed) {
  const C = classes.length, F = Xtr[0]?.length || 0
  const W = Array.from({ length: C }, () => new Array(F + 1).fill(0))
  const rng = mulberry32(seed)
  const idx = Xtr.map((_, i) => i)
  for (let epoch = 0; epoch < 35; epoch++) {
    const lr = 0.1 / (1 + epoch * 0.08)
    for (const i of shuffled(idx, rng)) {
      const x = Xtr[i]
      for (let c = 0; c < C; c++) {
        const yv = ytr[i] === classes[c] ? 1 : -1
        const w = W[c]
        let s = w[F]; for (let j = 0; j < F; j++) s += w[j] * x[j]
        if (yv * s < 1) {
          for (let j = 0; j < F; j++) w[j] += lr * (yv * x[j] - 0.001 * w[j])
          w[F] += lr * yv
        }
      }
    }
  }
  return Xte.map(point => {
    let best = 0, bestScore = -Infinity
    W.forEach((w, c) => {
      let s = w[F]; for (let j = 0; j < F; j++) s += w[j] * point[j]
      if (s > bestScore) { bestScore = s; best = c }
    })
    return classes[best]
  })
}

// --- Trees (shared by decision tree, random forest and AdaBoost stumps) ---

function gini(counts, total) {
  if (!total) return 0
  let s = 0
  for (const n of counts) { const p = n / total; s += p * p }
  return 1 - s
}

function weightedMajority(y, weights, idxs, classes, ci) {
  const counts = new Array(classes.length).fill(0)
  idxs.forEach(i => { counts[ci[y[i]]] += weights[i] })
  let best = 0
  counts.forEach((n, k) => { if (n > counts[best]) best = k })
  return classes[best]
}

function bestSplit(X, y, weights, idxs, feats, minLeaf, ci, C) {
  const totalCounts = new Array(C).fill(0)
  let totalW = 0
  idxs.forEach(i => { totalCounts[ci[y[i]]] += weights[i]; totalW += weights[i] })
  const baseImpurity = totalW * gini(totalCounts, totalW)
  let best = null
  for (const f of feats) {
    const sorted = [...idxs].sort((a, b) => X[a][f] - X[b][f])
    const left = new Array(C).fill(0)
    let leftW = 0, leftN = 0
    for (let p = 0; p < sorted.length - 1; p++) {
      const i = sorted[p]
      left[ci[y[i]]] += weights[i]; leftW += weights[i]; leftN++
      if (X[sorted[p + 1]][f] === X[i][f]) continue
      const rightN = sorted.length - leftN
      if (leftN < minLeaf || rightN < minLeaf) continue
      const rightW = totalW - leftW
      if (!leftW || !rightW) continue
      const right = totalCounts.map((t, k) => t - left[k])
      const gain = baseImpurity - leftW * gini(left, leftW) - rightW * gini(right, rightW)
      if (!best || gain > best.gain) best = { feat: f, thr: (X[i][f] + X[sorted[p + 1]][f]) / 2, gain }
    }
  }
  return best
}

function buildTree(X, y, weights, idxs, feats, depth, maxDepth, minLeaf, ci, classes) {
  const label = weightedMajority(y, weights, idxs, classes, ci)
  if (depth >= maxDepth || idxs.length < 2 * minLeaf) return { label }
  if (idxs.every(i => y[i] === y[idxs[0]])) return { label }
  const split = bestSplit(X, y, weights, idxs, feats, minLeaf, ci, classes.length)
  if (!split || split.gain <= 1e-9) return { label }
  const left = [], right = []
  idxs.forEach(i => { (X[i][split.feat] <= split.thr ? left : right).push(i) })
  if (!left.length || !right.length) return { label }
  return {
    label, feat: split.feat, thr: split.thr,
    left: buildTree(X, y, weights, left, feats, depth + 1, maxDepth, minLeaf, ci, classes),
    right: buildTree(X, y, weights, right, feats, depth + 1, maxDepth, minLeaf, ci, classes),
  }
}

function predictTree(node, x) {
  let cur = node
  while (cur.feat !== undefined) cur = x[cur.feat] <= cur.thr ? cur.left : cur.right
  return cur.label
}

const minLeafFor = n => Math.max(5, Math.min(25, Math.floor(n / 100)))

function treePredict(Xtr, ytr, Xte, classes) {
  const ci = classIndexOf(classes)
  const weights = Xtr.map(() => 1)
  const feats = Xtr[0].map((_, j) => j)
  const tree = buildTree(Xtr, ytr, weights, Xtr.map((_, i) => i), feats, 0, 8, minLeafFor(Xtr.length), ci, classes)
  return Xte.map(x => predictTree(tree, x))
}

function forestPredict(Xtr, ytr, Xte, classes, seed) {
  const ci = classIndexOf(classes)
  const rng = mulberry32(seed)
  const F = Xtr[0]?.length || 0
  const nTrees = Xtr.length > 2500 ? 10 : 14
  const kFeats = Math.max(1, Math.round(Math.sqrt(F)))
  const allFeats = Xtr[0].map((_, j) => j)
  const weights = Xtr.map(() => 1)
  const trees = []
  for (let t = 0; t < nTrees; t++) {
    const boot = []
    for (let i = 0; i < Xtr.length; i++) boot.push(Math.floor(rng() * Xtr.length))
    const feats = shuffled(allFeats, rng).slice(0, kFeats)
    trees.push(buildTree(Xtr, ytr, weights, boot, feats, 0, 9, minLeafFor(Xtr.length), ci, classes))
  }
  return Xte.map(x => {
    const votes = {}
    trees.forEach(tree => { const label = predictTree(tree, x); votes[label] = (votes[label] || 0) + 1 })
    let best = classes[0], bestN = -1
    classes.forEach(c => { if ((votes[c] || 0) > bestN) { bestN = votes[c] || 0; best = c } })
    return best
  })
}

function adaboostPredict(Xtr, ytr, Xte, classes) {
  const ci = classIndexOf(classes)
  const C = classes.length
  const n = Xtr.length
  let weights = Xtr.map(() => 1 / n)
  const feats = Xtr[0].map((_, j) => j)
  const allIdx = Xtr.map((_, i) => i)
  const rounds = []
  for (let round = 0; round < 40; round++) {
    const stump = buildTree(Xtr, ytr, weights, allIdx, feats, 0, 1, 5, ci, classes)
    let err = 0
    const preds = allIdx.map(i => predictTree(stump, Xtr[i]))
    preds.forEach((p, i) => { if (p !== ytr[i]) err += weights[i] })
    err = Math.min(0.499, Math.max(1e-6, err))
    if (err >= 1 - 1 / C) break
    const alpha = Math.log((1 - err) / err) + Math.log(C - 1)
    weights = weights.map((w, i) => w * Math.exp(alpha * (preds[i] !== ytr[i] ? 1 : 0)))
    const sum = weights.reduce((a, b) => a + b, 0)
    weights = weights.map(w => w / sum)
    rounds.push({ stump, alpha })
  }
  if (!rounds.length) return Xte.map(() => majorityLabel(ytr, classes))
  return Xte.map(x => {
    const scores = Object.fromEntries(classes.map(c => [c, 0]))
    rounds.forEach(({ stump, alpha }) => { scores[predictTree(stump, x)] += alpha })
    let best = classes[0]
    classes.forEach(c => { if (scores[c] > scores[best]) best = c })
    return best
  })
}

export const MODEL_NAMES = [
  'Majority baseline',
  'Nearest centroid',
  'Gaussian Naive Bayes',
  'K-nearest neighbors (k=3)',
  'K-nearest neighbors (k=5)',
  'Logistic regression',
  'Linear SVM',
  'Decision tree',
  'Random forest',
  'AdaBoost (stumps)',
]

// ctx: { Xtr, ytr, Xte, scaleXtr, scaleXte, classes, seed }
// Distance/linear models use scaled features; trees and Naive Bayes use raw.
export function runModel(name, ctx, task = 'classification') {
  const { Xtr, ytr, Xte, scaleXtr, scaleXte, classes, seed } = ctx
  const t0 = performance.now()
  let predictions
  if (task === 'regression') {
    switch (name) {
      case 'Ridge regression': predictions = ridgePredict(scaleXtr, ytr, scaleXte); break
      case 'K-nearest neighbors (k=5)': predictions = knnRegPredict(scaleXtr, ytr, scaleXte, Math.min(5, scaleXtr.length)); break
      case 'Decision tree': predictions = treeRegPredict(Xtr, ytr, Xte); break
      case 'Random forest': predictions = forestRegPredict(Xtr, ytr, Xte, seed); break
      default: { const m = ytr.reduce((s, v) => s + Number(v), 0) / Math.max(1, ytr.length); predictions = Xte.map(() => m) }
    }
    return { predictions, computeMs: performance.now() - t0 }
  }
  switch (name) {
    case 'Majority baseline': { const m = majorityLabel(ytr, classes); predictions = Xte.map(() => m); break }
    case 'Nearest centroid': predictions = centroidPredict(scaleXtr, ytr, scaleXte, classes); break
    case 'Gaussian Naive Bayes': predictions = gaussianNbPredict(Xtr, ytr, Xte, classes); break
    case 'K-nearest neighbors (k=3)': predictions = knnPredict(scaleXtr, ytr, scaleXte, Math.min(3, scaleXtr.length)); break
    case 'K-nearest neighbors (k=5)': predictions = knnPredict(scaleXtr, ytr, scaleXte, Math.min(5, scaleXtr.length)); break
    case 'Logistic regression': predictions = logisticPredict(scaleXtr, ytr, scaleXte, classes, seed); break
    case 'Linear SVM': predictions = svmPredict(scaleXtr, ytr, scaleXte, classes, seed); break
    case 'Decision tree': predictions = treePredict(Xtr, ytr, Xte, classes); break
    case 'Random forest': predictions = forestPredict(Xtr, ytr, Xte, classes, seed); break
    case 'AdaBoost (stumps)': predictions = adaboostPredict(Xtr, ytr, Xte, classes); break
    default: predictions = Xte.map(() => majorityLabel(ytr, classes))
  }
  return { predictions, computeMs: performance.now() - t0 }
}

// --- Task inference and model pools ---
// A numeric target with many distinct values is treated as regression;
// anything else is classification. Pools are deliberately different:
// regressors for continuous targets, classifiers otherwise. Very small
// datasets skip the forest and boosting, which are unstable there.

export function inferTask(rows, columns, target) {
  const vals = rows.map(r => String(r[target] ?? '').trim()).filter(Boolean)
  if (!vals.length) return 'classification'
  const numeric = vals.every(v => Number.isFinite(Number(v)))
  const unique = new Set(vals).size
  return numeric && unique > 20 && unique / vals.length > 0.05 ? 'regression' : 'classification'
}

export const REGRESSION_MODEL_NAMES = [
  'Mean baseline',
  'Ridge regression',
  'K-nearest neighbors (k=5)',
  'Decision tree',
  'Random forest',
]

export function modelPool(rows, columns, target) {
  const task = inferTask(rows, columns, target)
  if (task === 'regression') return { task, names: [...REGRESSION_MODEL_NAMES] }
  const names = [...MODEL_NAMES]
  if (rows.length < 200) return { task, names: names.filter(n => n !== 'Random forest' && n !== 'AdaBoost (stumps)') }
  return { task, names }
}

// --- Regressors ---

function solveLinear(A, b) {
  const n = A.length
  const M = A.map((row, i) => [...row, b[i]])
  for (let col = 0; col < n; col++) {
    let piv = col
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r
    ;[M[col], M[piv]] = [M[piv], M[col]]
    const d = M[col][col] || 1e-12
    for (let j = col; j <= n; j++) M[col][j] /= d
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const f = M[r][col]
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j]
    }
  }
  return M.map(r => r[n])
}

function ridgePredict(Xtr, ytr, Xte) {
  const F = Xtr[0]?.length || 0
  const y = ytr.map(Number)
  const D = F + 1
  const A = Array.from({ length: D }, () => new Array(D).fill(0))
  const b = new Array(D).fill(0)
  Xtr.forEach((row, i) => {
    const x = [...row, 1]
    for (let a = 0; a < D; a++) {
      b[a] += x[a] * y[i]
      for (let c = 0; c < D; c++) A[a][c] += x[a] * x[c]
    }
  })
  for (let a = 0; a < F; a++) A[a][a] += 1
  const w = solveLinear(A, b)
  return Xte.map(row => { let s = w[F]; for (let j = 0; j < F; j++) s += w[j] * row[j]; return s })
}

function knnRegPredict(Xtr, ytr, Xte, k) {
  const y = ytr.map(Number)
  return Xte.map(point => {
    const best = []
    for (let i = 0; i < Xtr.length; i++) {
      const row = Xtr[i]
      let d = 0
      for (let j = 0; j < row.length; j++) { const diff = row[j] - point[j]; d += diff * diff }
      if (best.length < k) { best.push({ d, i }); best.sort((a, b) => a.d - b.d || a.i - b.i) }
      else {
        const last = best[best.length - 1]
        if (d < last.d || (d === last.d && i < last.i)) { best[best.length - 1] = { d, i }; best.sort((a, b) => a.d - b.d || a.i - b.i) }
      }
    }
    return best.reduce((s, b) => s + y[b.i], 0) / Math.max(1, best.length)
  })
}

function bestSplitReg(X, y, idxs, feats, minLeaf) {
  const sseOf = (sum, sq, n) => sq - sum * sum / Math.max(1, n)
  const totalSum = idxs.reduce((s, i) => s + y[i], 0)
  const totalSq = idxs.reduce((s, i) => s + y[i] * y[i], 0)
  const base = sseOf(totalSum, totalSq, idxs.length)
  let best = null
  for (const f of feats) {
    const sorted = [...idxs].sort((a, b) => X[a][f] - X[b][f])
    let lSum = 0, lSq = 0, lN = 0
    for (let p = 0; p < sorted.length - 1; p++) {
      const i = sorted[p]
      lSum += y[i]; lSq += y[i] * y[i]; lN++
      if (X[sorted[p + 1]][f] === X[i][f]) continue
      const rN = sorted.length - lN
      if (lN < minLeaf || rN < minLeaf) continue
      const gain = base - sseOf(lSum, lSq, lN) - sseOf(totalSum - lSum, totalSq - lSq, rN)
      if (!best || gain > best.gain) best = { feat: f, thr: (X[i][f] + X[sorted[p + 1]][f]) / 2, gain }
    }
  }
  return best
}

function buildTreeReg(X, y, idxs, feats, depth, maxDepth, minLeaf) {
  const mean = idxs.reduce((s, i) => s + y[i], 0) / Math.max(1, idxs.length)
  if (depth >= maxDepth || idxs.length < 2 * minLeaf) return { value: mean }
  const split = bestSplitReg(X, y, idxs, feats, minLeaf)
  if (!split || split.gain <= 1e-9) return { value: mean }
  const left = [], right = []
  idxs.forEach(i => { (X[i][split.feat] <= split.thr ? left : right).push(i) })
  if (!left.length || !right.length) return { value: mean }
  return {
    value: mean, feat: split.feat, thr: split.thr,
    left: buildTreeReg(X, y, left, feats, depth + 1, maxDepth, minLeaf),
    right: buildTreeReg(X, y, right, feats, depth + 1, maxDepth, minLeaf),
  }
}

function predictTreeReg(node, x) {
  let cur = node
  while (cur.feat !== undefined) cur = x[cur.feat] <= cur.thr ? cur.left : cur.right
  return cur.value
}

function treeRegPredict(Xtr, ytr, Xte) {
  const y = ytr.map(Number)
  const feats = Xtr[0].map((_, j) => j)
  const tree = buildTreeReg(Xtr, y, Xtr.map((_, i) => i), feats, 0, 8, minLeafFor(Xtr.length))
  return Xte.map(x => predictTreeReg(tree, x))
}

function forestRegPredict(Xtr, ytr, Xte, seed) {
  const y = ytr.map(Number)
  const rng = mulberry32(seed)
  const F = Xtr[0]?.length || 0
  const nTrees = Xtr.length > 2500 ? 10 : 14
  const kFeats = Math.max(1, Math.round(Math.sqrt(F)))
  const allFeats = Xtr[0].map((_, j) => j)
  const trees = []
  for (let t = 0; t < nTrees; t++) {
    const boot = []
    for (let i = 0; i < Xtr.length; i++) boot.push(Math.floor(rng() * Xtr.length))
    const feats = shuffled(allFeats, rng).slice(0, kFeats)
    trees.push(buildTreeReg(Xtr, y, boot, feats, 0, 9, minLeafFor(Xtr.length)))
  }
  return Xte.map(x => trees.reduce((s, tree) => s + predictTreeReg(tree, x), 0) / Math.max(1, trees.length))
}

// Plain round-robin K-fold for regression targets, where stratified
// grouping by exact value would collapse every row into fold 0.
export function kFolds(n, foldCount = 5) {
  const folds = Array.from({ length: foldCount }, () => [])
  for (let i = 0; i < n; i++) folds[i % foldCount].push(i)
  return folds
}

// Pooled out-of-fold metrics. Classification returns percentage points;
// regression returns raw units. Macro averages treat every class equally,
// which matters on imbalanced targets where plain accuracy flatters.
export function computeMetrics(task, yTrue, yPred) {
  const n = yTrue.length
  if (!n) return task === 'regression' ? { mae: 0, rmse: 0, r2: 0 } : { accuracy: 0, precision: 0, recall: 0, f1: 0, balancedAccuracy: 0 }
  if (task === 'regression') {
    const yt = yTrue.map(Number), yp = yPred.map(Number)
    const mean = yt.reduce((s, v) => s + v, 0) / n
    let absSum = 0, sqRes = 0, sqTot = 0
    yt.forEach((v, i) => { const d = v - yp[i]; absSum += Math.abs(d); sqRes += d * d; sqTot += (v - mean) ** 2 })
    return { mae: absSum / n, rmse: Math.sqrt(sqRes / n), r2: sqTot ? 1 - sqRes / sqTot : 0 }
  }
  const classes = [...new Set([...yTrue, ...yPred])].sort()
  const tp = Object.fromEntries(classes.map(c => [c, 0]))
  const fp = Object.fromEntries(classes.map(c => [c, 0]))
  const fn = Object.fromEntries(classes.map(c => [c, 0]))
  let correct = 0
  yTrue.forEach((t, i) => {
    const p = yPred[i]
    if (String(p) === String(t)) { correct++; tp[t]++ } else { fp[p]++; fn[t]++ }
  })
  let precisionSum = 0, recallSum = 0, f1Sum = 0
  classes.forEach(c => {
    const precision = tp[c] + fp[c] ? tp[c] / (tp[c] + fp[c]) : 0
    const recall = tp[c] + fn[c] ? tp[c] / (tp[c] + fn[c]) : 0
    precisionSum += precision; recallSum += recall
    f1Sum += precision + recall ? 2 * precision * recall / (precision + recall) : 0
  })
  const k = classes.length
  return {
    accuracy: correct / n * 100,
    precision: precisionSum / k * 100,
    recall: recallSum / k * 100,
    f1: f1Sum / k * 100,
    balancedAccuracy: recallSum / k * 100,
  }
}
