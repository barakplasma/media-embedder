/**
 * Projection worker: runs UMAP / t-SNE / PCA off the main thread.
 * For > 1,500 items, projects an evenly spaced sample and places the rest via
 * cosine-weighted nearest sampled neighbors.
 */

import * as druid from '@saehrimnir/druidjs'
import type { ProjectionRequest, ProjectionResponse } from './types'

const MAX_LAYOUT_POINTS = 1500
const K_PLACE = 5

function layout(method: ProjectionRequest['method'], nNeighbors: number, rows: Float32Array[]) {
  const n = rows.length
  const matrix = druid.Matrix.from(rows.map((r) => Float64Array.from(r)))
  let result: druid.Matrix

  if (method === 'TSNE') {
    result = new druid.TSNE(matrix, { d: 2, perplexity: Math.min(30, Math.max(2, Math.floor(n / 3))) }).transform()
  } else if (method === 'PCA') {
    result = new druid.PCA(matrix, { d: 2 }).transform()
  } else {
    result = new druid.UMAP(matrix, {
      d: 2,
      n_neighbors: Math.max(2, Math.min(nNeighbors, n - 1)),
      local_connectivity: 1
    }).transform()
  }
  return result.to2dArray()
}

function placeByNeighbours(
  flat: Float32Array,
  n: number,
  dim: number,
  picked: number[],
  pos: ArrayLike<number>[]
): Float64Array {
  const points = new Float64Array(n * 2)
  const isPicked = new Map(picked.map((p, j) => [p, j]))

  for (let i = 0; i < n; i++) {
    const j = isPicked.get(i)
    if (j !== undefined) {
      points[i * 2] = pos[j][0]
      points[i * 2 + 1] = pos[j][1]
      continue
    }
    const baseI = i * dim
    const best: [number, number][] = []
    for (let j2 = 0; j2 < picked.length; j2++) {
      const baseP = picked[j2] * dim
      let sim = 0
      for (let k = 0; k < dim; k++) sim += flat[baseI + k] * flat[baseP + k]
      if (best.length < K_PLACE || sim > best[best.length - 1][0]) {
        best.push([sim, j2])
        best.sort((a, b) => b[0] - a[0])
        if (best.length > K_PLACE) best.pop()
      }
    }
    let x = 0
    let y = 0
    let wsum = 0
    for (const [sim, j2] of best) {
      const w = Math.exp(10 * sim)
      x += w * pos[j2][0]
      y += w * pos[j2][1]
      wsum += w
    }
    points[i * 2] = x / wsum
    points[i * 2 + 1] = y / wsum
  }
  return points
}

function project({ method, nNeighbors, flat, n, dim }: ProjectionRequest): Float64Array {
  const m = Math.min(n, MAX_LAYOUT_POINTS)
  const picked = Array.from({ length: m }, (_, j) => Math.floor((j * n) / m))
  const rows = picked.map((idx) => flat.subarray(idx * dim, (idx + 1) * dim))
  const pos = layout(method, Math.min(nNeighbors, m - 1), rows)
  if (m === n) {
    const points = new Float64Array(n * 2)
    for (let i = 0; i < n; i++) {
      points[i * 2] = pos[i][0]
      points[i * 2 + 1] = pos[i][1]
    }
    return points
  }
  return placeByNeighbours(flat, n, dim, picked, pos)
}

self.addEventListener('message', (event: MessageEvent<ProjectionRequest>) => {
  const { id } = event.data
  try {
    const points = project(event.data)
    ;(self as unknown as Worker).postMessage({ type: 'projected', id, points } satisfies ProjectionResponse, [
      points.buffer
    ])
  } catch (err) {
    const e = err instanceof Error ? err : new Error(String(err))
    ;(self as unknown as Worker).postMessage({
      type: 'error',
      id,
      message: e.message,
      name: e.name
    } satisfies ProjectionResponse)
  }
})
