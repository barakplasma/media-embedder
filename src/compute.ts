/**
 * Pure compute functions: layout relaxation, folder grid, cosine similarity,
 * spatial grid culling, k-means, and directional neighbor navigation.
 */

import type { Camera, PhotoFile, Point } from './types'

export const THUMB_WORLD = 48

const yieldFrame = () => new Promise<void>((resolve) => setTimeout(resolve, 0))
const YIELD_BUDGET_MS = 12
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now())

export async function kmeansAsync(points: number[][], k: number, maxIter = 50): Promise<Int32Array> {
  const n = points.length
  if (n === 0) return new Int32Array(0)
  k = Math.max(1, Math.min(k, n))

  const idx = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
  }
  const centroids = idx.slice(0, k).map((i) => [points[i][0], points[i][1]])
  const labels = new Int32Array(n)
  let lastYield = now()

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false
    for (let i = 0; i < n; i++) {
      let best = 0
      let bestD = Infinity
      const px = points[i][0]
      const py = points[i][1]
      for (let j = 0; j < k; j++) {
        const dx = px - centroids[j][0]
        const dy = py - centroids[j][1]
        const d = dx * dx + dy * dy
        if (d < bestD) {
          bestD = d
          best = j
        }
      }
      if (labels[i] !== best) {
        labels[i] = best
        changed = true
      }
    }
    if (now() - lastYield > YIELD_BUDGET_MS) {
      await yieldFrame()
      lastYield = now()
    }
    if (!changed) break

    const sx = new Float64Array(k)
    const sy = new Float64Array(k)
    const cnt = new Int32Array(k)
    for (let i = 0; i < n; i++) {
      const c = labels[i]
      sx[c] += points[i][0]
      sy[c] += points[i][1]
      cnt[c]++
    }
    for (let j = 0; j < k; j++) {
      if (cnt[j]) {
        centroids[j][0] = sx[j] / cnt[j]
        centroids[j][1] = sy[j] / cnt[j]
      }
    }
  }
  return labels
}

/** Normalize projected points into world space and relax overlaps with a spatial grid. */
export async function spreadPointsAsync(projectedPoints: number[][], density: number): Promise<Point[]> {
  const n = projectedPoints.length
  if (n === 0) return []

  const sortedX = projectedPoints.map((p) => p[0]).sort((a, b) => a - b)
  const sortedY = projectedPoints.map((p) => p[1]).sort((a, b) => a - b)
  const cx = sortedX[n >> 1]
  const cy = sortedY[n >> 1]
  const radii = projectedPoints
    .map(([x, y]) => Math.max(Math.abs(x - cx), Math.abs(y - cy)))
    .sort((a, b) => a - b)
  const r = radii[Math.floor((n - 1) * 0.95)] || radii[n - 1] || 1

  const vsize = Math.sqrt(n) * THUMB_WORLD * 1.4 * density
  const xs = new Float64Array(n)
  const ys = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    xs[i] = ((projectedPoints[i][0] - cx) / r) * vsize
    ys[i] = ((projectedPoints[i][1] - cy) / r) * vsize
  }

  const CELL = THUMB_WORLD * 2 * density
  const invCell = 1 / CELL
  const GRID_STRIDE = 200003
  const grid = new Map<number, number[]>()
  let lastYield = now()

  for (let iter = 0; iter < 60; iter++) {
    grid.clear()
    for (let i = 0; i < n; i++) {
      const key = Math.floor(xs[i] * invCell) * GRID_STRIDE + Math.floor(ys[i] * invCell)
      const bucket = grid.get(key)
      if (bucket) bucket.push(i)
      else grid.set(key, [i])
    }
    let moved = false
    for (let i = 0; i < n; i++) {
      const gx = Math.floor(xs[i] * invCell)
      const gy = Math.floor(ys[i] * invCell)
      for (let dgx = -1; dgx <= 1; dgx++) {
        for (let dgy = -1; dgy <= 1; dgy++) {
          const bucket = grid.get((gx + dgx) * GRID_STRIDE + (gy + dgy))
          if (!bucket) continue
          for (const j of bucket) {
            if (j <= i) continue
            const dx = xs[j] - xs[i]
            const dy = ys[j] - ys[i]
            const d2 = dx * dx + dy * dy
            if (d2 < THUMB_WORLD * THUMB_WORLD) {
              const dist = Math.sqrt(d2)
              const push = (THUMB_WORLD - dist) / 2 + 0.1
              const angle = i * 7919 + j * 104729
              const nx = dist > 0 ? dx / dist : Math.cos(angle)
              const ny = dist > 0 ? dy / dist : Math.sin(angle)
              xs[i] -= nx * push
              ys[i] -= ny * push
              xs[j] += nx * push
              ys[j] += ny * push
              moved = true
            }
          }
        }
      }
    }
    if (now() - lastYield > YIELD_BUDGET_MS) {
      await yieldFrame()
      lastYield = now()
    }
    if (!moved) break
  }

  const out: Point[] = new Array(n)
  for (let i = 0; i < n; i++) out[i] = [xs[i], ys[i]]
  return out
}

/** Deterministic folder-and-date grid layout (used while embedding and in Viewer-Only mode). */
export function generateFolderGridLayout(files: Pick<PhotoFile, 'name' | 'lastModified'>[]): Point[] {
  if (files.length === 0) return []
  const groups = new Map<string, Array<{ index: number; lastModified: number }>>()
  for (let i = 0; i < files.length; i++) {
    const parts = files[i].name.split('/')
    const folder = parts.slice(0, -1).join('/') || '(root)'
    let list = groups.get(folder)
    if (!list) groups.set(folder, (list = []))
    list.push({ index: i, lastModified: files[i].lastModified })
  }

  const sortedFolders = [...groups.entries()]
    .map(([folder, items]) => {
      items.sort((a, b) => a.lastModified - b.lastModified)
      return { folder, items }
    })
    .sort((a, b) => a.folder.localeCompare(b.folder))

  const foldersPerRow = Math.ceil(Math.sqrt(sortedFolders.length * 1.5))
  let maxPerCol = 0
  for (const { items } of sortedFolders) {
    maxPerCol = Math.max(maxPerCol, Math.ceil(Math.sqrt(items.length)))
  }
  const folderStep = THUMB_WORLD * (maxPerCol + 1.5) * 1.5
  const fileStep = THUMB_WORLD * 1.4
  const points = new Array<Point>(files.length)

  for (let fi = 0; fi < sortedFolders.length; fi++) {
    const { items } = sortedFolders[fi]
    const ox = (fi % foldersPerRow) * folderStep
    const oy = Math.floor(fi / foldersPerRow) * folderStep
    const cols = Math.ceil(Math.sqrt(items.length))
    for (let i = 0; i < items.length; i++) {
      points[items[i].index] = [ox + (i % cols) * fileStep, oy + Math.floor(i / cols) * fileStep]
    }
  }
  return points
}

/** Exact cosine similarity scan over unit vectors (returns best-first sorted indices and scores). */
export function searchByCosine(
  query: Float32Array,
  vectors: Float32Array[]
): { indices: Int32Array; scores: Float32Array } {
  const n = vectors.length
  const dims = query.length
  const scores = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const v = vectors[i]
    if (!v || v.length === 0) {
      scores[i] = -1
      continue
    }
    const limit = Math.min(v.length, dims)
    let dot = 0
    for (let j = 0; j < limit; j++) dot += v[j] * query[j]
    scores[i] = dot
  }
  const indices = new Int32Array(n)
  for (let i = 0; i < n; i++) indices[i] = i
  indices.sort((a, b) => scores[b] - scores[a])
  return { indices, scores }
}

export function formatEta(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return ''
  const total = Math.max(1, Math.round(seconds))
  if (total < 90) return `~${total}s left`
  const m = Math.floor(total / 60)
  const s = total % 60
  if (m < 60) return `~${m}m ${s}s left`
  return `~${Math.floor(m / 60)}h ${m % 60}m left`
}

export function formatDuration(sec: number): string {
  if (!Number.isFinite(sec)) return '—'
  const s = Math.max(0, Math.round(sec))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`
  if (m > 0) return `${m}m ${String(s % 60).padStart(2, '0')}s`
  return `${s % 60}s`
}

// ── Spatial Grid Frustum Culling + Hoare Quickselect ─────────────────────────
function selectSmallest(order: Int32Array, keys: Float64Array, k: number): void {
  let left = 0
  let right = order.length - 1
  while (right > left) {
    const pivot = keys[order[(left + right) >> 1]]
    let i = left
    let j = right
    while (i <= j) {
      while (keys[order[i]] < pivot) i++
      while (keys[order[j]] > pivot) j--
      if (i <= j) {
        const t = order[i]
        order[i] = order[j]
        order[j] = t
        i++
        j--
      }
    }
    if (k - 1 <= j) right = j
    else if (k - 1 >= i) left = i
    else break
  }
}

interface Grid {
  minX: number
  minY: number
  cell: number
  gw: number
  gh: number
  start: Int32Array
  items: Int32Array
}

const gridCache = new WeakMap<readonly Point[], Grid | null>()

function gridFor(pts: readonly Point[]): Grid | null {
  let g = gridCache.get(pts)
  if (g !== undefined) return g
  const n = pts.length
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (let i = 0; i < n; i++) {
    const [x, y] = pts[i]
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
  }
  const w = maxX - minX
  const h = maxY - minY
  if (!Number.isFinite(w) || !Number.isFinite(h)) {
    gridCache.set(pts, null)
    return null
  }
  const cell = Math.max(128, Math.sqrt((w * h * 2) / Math.max(n, 1)))
  const gw = Math.floor(w / cell) + 1
  const gh = Math.floor(h / cell) + 1
  const cellOf = (x: number, y: number) => Math.floor((y - minY) / cell) * gw + Math.floor((x - minX) / cell)
  const start = new Int32Array(gw * gh + 1)
  for (let i = 0; i < n; i++) start[cellOf(pts[i][0], pts[i][1]) + 1]++
  for (let c = 0; c < gw * gh; c++) start[c + 1] += start[c]
  const fill = start.slice(0, -1)
  const items = new Int32Array(n)
  for (let i = 0; i < n; i++) items[fill[cellOf(pts[i][0], pts[i][1])]++] = i
  g = { minX, minY, cell, gw, gh, start, items }
  gridCache.set(pts, g)
  return g
}

export function cullAndPrioritize(
  pts: readonly Point[],
  camera: Camera,
  viewportW: number,
  viewportH: number,
  half: number,
  rank: Int32Array | null,
  budget: number,
  indexed = false
): number[] {
  const s = camera.scale
  const cxW = viewportW / 2
  const cyW = viewportH / 2
  const visible: number[] = []
  const g = indexed && pts.length > 0 ? gridFor(pts) : null

  if (g) {
    const x0 = camera.x - (cxW + half) / s
    const x1 = camera.x + (viewportW - cxW + half) / s
    const y0 = camera.y - (cyW + half) / s
    const y1 = camera.y + (viewportH - cyW + half) / s
    const cx0 = Math.max(0, Math.floor((x0 - g.minX) / g.cell))
    const cx1 = Math.min(g.gw - 1, Math.floor((x1 - g.minX) / g.cell))
    const cy0 = Math.max(0, Math.floor((y0 - g.minY) / g.cell))
    const cy1 = Math.min(g.gh - 1, Math.floor((y1 - g.minY) / g.cell))
    for (let cy = cy0; cy <= cy1; cy++) {
      for (let cx = cx0; cx <= cx1; cx++) {
        const c = cy * g.gw + cx
        for (let p = g.start[c]; p < g.start[c + 1]; p++) {
          const i = g.items[p]
          const sx = (pts[i][0] - camera.x) * s + cxW
          const sy = (pts[i][1] - camera.y) * s + cyW
          if (sx + half >= 0 && sx - half <= viewportW && sy + half >= 0 && sy - half <= viewportH) {
            visible.push(i)
          }
        }
      }
    }
    if (visible.length <= budget) visible.sort((a, b) => a - b)
  } else {
    for (let i = 0; i < pts.length; i++) {
      const sx = (pts[i][0] - camera.x) * s + cxW
      const sy = (pts[i][1] - camera.y) * s + cyW
      if (sx + half >= 0 && sx - half <= viewportW && sy + half >= 0 && sy - half <= viewportH) {
        visible.push(i)
      }
    }
  }

  if (visible.length > budget) {
    const m = visible.length
    const keys = new Float64Array(m)
    for (let p = 0; p < m; p++) {
      const i = visible[p]
      if (rank && rank[i] < 24) {
        keys[p] = rank[i] - 1e15
      } else {
        const dx = pts[i][0] - camera.x
        const dy = pts[i][1] - camera.y
        keys[p] = dx * dx + dy * dy
      }
    }
    const order = new Int32Array(m)
    for (let p = 0; p < m; p++) order[p] = p
    selectSmallest(order, keys, budget)
    const head = Array.from(order.subarray(0, budget))
    head.sort((a, b) => keys[a] - keys[b])
    const out = new Array<number>(budget)
    for (let p = 0; p < budget; p++) out[p] = visible[head[p]]
    return out
  }

  return visible
}

/** Directional nearest-neighbor navigation on the 2D map. */
export function getNextImageInDirection(
  currentIndex: number,
  points: readonly Point[],
  direction: 'left' | 'right' | 'up' | 'down'
): number {
  if (points.length <= 1) return currentIndex
  const cur = points[currentIndex]
  const dx = direction === 'left' ? -1 : direction === 'right' ? 1 : 0
  const dy = direction === 'up' ? -1 : direction === 'down' ? 1 : 0

  let bestIdx = -1
  let minCost = Infinity
  for (let i = 0; i < points.length; i++) {
    if (i === currentIndex) continue
    const vx = points[i][0] - cur[0]
    const vy = points[i][1] - cur[1]
    const proj = vx * dx + vy * dy
    if (proj <= 0) continue
    const orth = Math.abs(vx * dy - vy * dx)
    const cost = proj * proj + orth * orth * 5
    if (cost < minCost) {
      minCost = cost
      bestIdx = i
    }
  }
  if (bestIdx !== -1) return bestIdx

  // Wrap around to the far side along the same row/column
  let wrapIdx = -1
  let minWrap = Infinity
  for (let i = 0; i < points.length; i++) {
    if (i === currentIndex) continue
    const vx = points[i][0] - cur[0]
    const vy = points[i][1] - cur[1]
    const proj = vx * dx + vy * dy
    const orth = Math.abs(vx * dy - vy * dx)
    const score = proj + orth * 2
    if (score < minWrap) {
      minWrap = score
      wrapIdx = i
    }
  }
  return wrapIdx !== -1 ? wrapIdx : currentIndex
}
