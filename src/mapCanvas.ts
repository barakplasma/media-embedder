/**
 * DPR-aware infinite 2D map canvas with spatial grid culling, progressive LOD tile LRU,
 * smooth layout tweening, visual similarity highlighting, and desktop + mobile touch gestures.
 * Zero objectURL allocation — decodes directly from File blobs via createImageBitmap.
 */

import { cullAndPrioritize, THUMB_WORLD } from './compute'
import { decodeBoundedBitmap, extractVideoFrames } from './media'
import { IS_MOBILE, THUMB_PX } from './models'
import type { Camera, PhotoFile, Point } from './types'

const CLUSTER_COLORS = ['#f87171', '#fb923c', '#facc15', '#4ade80', '#38bdf8', '#818cf8', '#f472b6', '#a78bfa']
const MAX_THUMBS = 2000
const FULL_LOD_PX = 120
const FULL_TILE_BUDGET = (IS_MOBILE ? 128 : 256) * 1024 * 1024
const TWEEN_MS = 450

interface FullTile {
  bmp: ImageBitmap
  px: number
  bytes: number
  frame: number
}

export class MapCanvas {
  private canvas: HTMLCanvasElement
  private ctx: CanvasRenderingContext2D
  private camera: Camera = { x: 0, y: 0, scale: 1 }
  private files: PhotoFile[] = []
  private points: Point[] = []
  private clusters: Int32Array | null = null
  private failedIndices = new Set<number>()
  private selectedIndex: number | null = null
  private drawBudget = IS_MOBILE ? 150 : 400

  // Visual similarity highlight state
  private simRank: Int32Array | null = null
  private simAnchor: number | null = null

  // Thumbnail LRU (96px)
  private thumbs: (ImageBitmap | null)[] = []
  private thumbLRU = new Set<number>()
  private thumbDecoding = new Set<number>()
  private thumbFailed = new Set<number>()

  // High-res LOD tile LRU (512px / 1024px)
  private fullTiles = new Map<number, FullTile>()
  private fullPending = new Map<number, { px: number; frame: number }>()
  private fullFailed = new Set<number>()
  private fullBytes = 0
  private frameCounter = 0

  // Layout easing
  private tween: { from: Point[]; start: number } | null = null
  private displayed: Point[] = []
  private renderQueued = false
  private dpr = Math.min(window.devicePixelRatio || 1, 2)

  // Pointer & pinch tracking
  private pointers = new Map<number, { x: number; y: number }>()
  private dragStart: { x: number; y: number } | null = null
  private dragged = false
  private pinchDist = 0
  private pinchMid = { x: 0, y: 0 }

  public onSelect: ((index: number) => void) | null = null

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    const ctx = canvas.getContext('2d', { alpha: false })
    if (!ctx) throw new Error('Could not acquire 2D canvas context')
    this.ctx = ctx
    this.resize()
    this.bindEvents()
  }

  setDrawBudget(budget: number): void {
    this.drawBudget = budget
    this.scheduleRender()
  }

  setFiles(files: PhotoFile[], points: Point[]): void {
    this.clearResources()
    this.files = files
    this.points = points
    this.displayed = points
    this.tween = null
    this.clusters = null
    this.failedIndices.clear()
    this.selectedIndex = null
    this.simRank = null
    this.simAnchor = null
    this.thumbs = new Array<ImageBitmap | null>(files.length).fill(null)
    this.fitCamera()
    this.scheduleRender()
  }

  setLayout(points: Point[], clusters: Int32Array | null, failed?: Set<number>, animate = true): void {
    const from = this.tween ? this.displayed : this.points
    this.points = points
    this.clusters = clusters
    if (failed) this.failedIndices = failed
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    this.tween = animate && from.length === points.length && !reduce ? { from, start: performance.now() } : null
    this.fitCamera()
    this.scheduleRender()
  }

  setSelected(index: number | null, centerOnItem = false): void {
    this.selectedIndex = index
    if (centerOnItem && index !== null && this.points[index]) {
      this.camera.x = this.points[index][0]
      this.camera.y = this.points[index][1]
    }
    this.scheduleRender()
  }

  getSelected(): number | null {
    return this.selectedIndex
  }

  getPoints(): readonly Point[] {
    return this.points
  }

  setSimilarity(sortedIndices: Int32Array | null, anchorIndex: number | null): void {
    if (!sortedIndices) {
      this.simRank = null
      this.simAnchor = null
    } else {
      const rank = new Int32Array(sortedIndices.length)
      for (let r = 0; r < sortedIndices.length; r++) rank[sortedIndices[r]] = r
      this.simRank = rank
      this.simAnchor = anchorIndex
    }
    this.scheduleRender()
  }

  fitCamera(): void {
    const pts = this.points
    if (pts.length === 0) {
      this.camera = { x: 0, y: 0, scale: 1 }
      return
    }
    let minX = Infinity
    let maxX = -Infinity
    let minY = Infinity
    let maxY = -Infinity
    for (const [x, y] of pts) {
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
    const w = Math.max(maxX - minX + THUMB_WORLD * 2, THUMB_WORLD * 2)
    const h = Math.max(maxY - minY + THUMB_WORLD * 2, THUMB_WORLD * 2)
    const vw = this.canvas.clientWidth || window.innerWidth
    const vh = this.canvas.clientHeight || window.innerHeight
    this.camera.x = (minX + maxX) / 2
    this.camera.y = (minY + maxY) / 2
    this.camera.scale = Math.min(20, Math.max(0.02, Math.min((vw * 0.86) / w, (vh * 0.82) / h)))
    this.scheduleRender()
  }

  clearResources(): void {
    for (const bm of this.thumbs) bm?.close()
    this.thumbs = []
    this.thumbLRU.clear()
    this.thumbDecoding.clear()
    this.thumbFailed.clear()
    this.clearFullTiles()
  }

  private clearFullTiles(): void {
    for (const tile of this.fullTiles.values()) tile.bmp.close()
    this.fullTiles.clear()
    this.fullPending.clear()
    this.fullFailed.clear()
    this.fullBytes = 0
  }

  private resize(): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = window.innerWidth
    const h = window.innerHeight
    this.canvas.width = Math.round(w * this.dpr)
    this.canvas.height = Math.round(h * this.dpr)
    this.scheduleRender()
  }

  scheduleRender(): void {
    if (this.renderQueued) return
    this.renderQueued = true
    requestAnimationFrame(() => {
      this.renderQueued = false
      this.render()
    })
  }

  private lazyDecodeThumb(idx: number): void {
    if (this.thumbDecoding.has(idx) || this.thumbs[idx] || this.thumbFailed.has(idx)) return
    const f = this.files[idx]
    if (!f) return
    this.thumbDecoding.add(idx)

    const finish = (bm: ImageBitmap | null) => {
      if (this.files[idx] !== f) {
        bm?.close()
        return
      }
      this.thumbDecoding.delete(idx)
      if (!bm) {
        this.thumbFailed.add(idx)
        return
      }
      this.thumbs[idx] = bm
      this.thumbLRU.delete(idx)
      this.thumbLRU.add(idx)
      while (this.thumbLRU.size > MAX_THUMBS) {
        const old = this.thumbLRU.values().next().value
        if (old === undefined) break
        this.thumbLRU.delete(old)
        this.thumbs[old]?.close()
        this.thumbs[old] = null
      }
      this.scheduleRender()
    }

    if (f.isVideo) {
      extractVideoFrames(f.file, 1, 160)
        .then(([frame]) => finish(frame ?? null))
        .catch(() => finish(null))
    } else {
      decodeBoundedBitmap(f.file, THUMB_PX, 'low')
        .then(finish)
        .catch(() => finish(null))
    }
  }

  private requestFullTile(idx: number, px: number): void {
    const f = this.files[idx]
    if (!f || f.isVideo) return
    this.fullPending.set(idx, { px, frame: this.frameCounter })
    decodeBoundedBitmap(f.file, px, 'high')
      .then((bmp) => {
        const job = this.fullPending.get(idx)
        this.fullPending.delete(idx)
        if (!job || this.files[idx] !== f) {
          bmp.close()
          return
        }
        const bytes = bmp.width * bmp.height * 4
        const prev = this.fullTiles.get(idx)
        if (prev) {
          prev.bmp.close()
          this.fullBytes -= prev.bytes
        }
        this.fullTiles.set(idx, { bmp, px, bytes, frame: this.frameCounter })
        this.fullBytes += bytes
        this.evictFullTiles(FULL_TILE_BUDGET)
        this.scheduleRender()
      })
      .catch(() => {
        this.fullPending.delete(idx)
        if (this.files[idx] === f) this.fullFailed.add(idx)
      })
  }

  private evictFullTiles(limit: number): void {
    for (const [k, tile] of this.fullTiles) {
      if (this.fullBytes <= limit) break
      if (tile.frame === this.frameCounter) continue
      tile.bmp.close()
      this.fullBytes -= tile.bytes
      this.fullTiles.delete(k)
    }
  }

  private render(): void {
    const ctx = this.ctx
    const vw = this.canvas.width / this.dpr
    const vh = this.canvas.height / this.dpr

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    const isLight = window.matchMedia?.('(prefers-color-scheme: light)').matches
    ctx.fillStyle = isLight ? '#eaeef2' : '#0b0e14'
    ctx.fillRect(0, 0, vw, vh)

    const target = this.points
    if (target.length === 0) return

    let pts = target
    if (this.tween) {
      const t = Math.min(1, (performance.now() - this.tween.start) / TWEEN_MS)
      const ease = 1 - (1 - t) ** 3
      const from = this.tween.from
      pts = target.map((p, i) => [
        from[i][0] + (p[0] - from[i][0]) * ease,
        from[i][1] + (p[1] - from[i][1]) * ease
      ])
      this.displayed = pts
      if (t < 1) this.scheduleRender()
      else this.tween = null
    } else {
      this.displayed = target
    }

    const s = this.camera.scale
    const cxW = vw / 2
    const cyW = vh / 2
    const drawSize = THUMB_WORLD * s
    const half = drawSize / 2
    const useFull = drawSize >= FULL_LOD_PX
    this.frameCounter++

    const visible = cullAndPrioritize(
      pts,
      this.camera,
      vw,
      vh,
      half,
      this.simRank,
      this.drawBudget,
      pts === target
    )

    const fullMisses: [number, number][] = []
    const keepSimilar = Math.max(12, Math.ceil(pts.length * 0.15))

    for (const i of visible) {
      const sx = (pts[i][0] - this.camera.x) * s + cxW
      const sy = (pts[i][1] - this.camera.y) * s + cyW

      let alpha = 0.94
      let sizeMul = 1
      let border: string | null = null

      if (this.simRank) {
        const r = this.simRank[i]
        if (i === this.simAnchor) {
          border = '#ffffff'
          sizeMul = 1.15
          alpha = 1
        } else if (r < keepSimilar) {
          sizeMul = 1 - 0.55 * (r / keepSimilar)
          if (r < 24) border = '#facc15'
        } else {
          sizeMul = 0.35
          alpha = 0.12
        }
      }

      const isSelected = i === this.selectedIndex
      if (isSelected) {
        border = '#ffffff'
        alpha = 1
      }

      const ds = drawSize * sizeMul
      const clr =
        border ??
        (this.clusters ? CLUSTER_COLORS[this.clusters[i] % CLUSTER_COLORS.length] : '#6b7280')

      let bmp: ImageBitmap | null = null
      const f = this.files[i]
      if (useFull && f && !f.isVideo) {
        const want = ds <= 512 ? 512 : 1024
        const tile = this.fullTiles.get(i)
        if (tile) {
          tile.frame = this.frameCounter
          this.fullTiles.delete(i)
          this.fullTiles.set(i, tile)
          bmp = tile.bmp
        }
        if ((!tile || tile.px < want) && !this.fullFailed.has(i)) {
          const job = this.fullPending.get(i)
          if (job) job.frame = this.frameCounter
          else fullMisses.push([i, want])
        }
      }

      if (!bmp) {
        bmp = this.thumbs[i]
        if (!bmp) this.lazyDecodeThumb(i)
        else {
          this.thumbLRU.delete(i)
          this.thumbLRU.add(i)
        }
      }

      if (bmp && bmp.width > 0) {
        const ratio = bmp.width / bmp.height
        const dw = ratio >= 1 ? ds : ds * ratio
        const dh = ratio >= 1 ? ds / ratio : ds
        const x = sx - dw / 2
        const y = sy - dh / 2
        ctx.globalAlpha = alpha
        ctx.drawImage(bmp, x, y, dw, dh)
        ctx.globalAlpha = 1
        ctx.strokeStyle = clr
        ctx.lineWidth = isSelected || i === this.simAnchor ? 3 : 1.25
        ctx.strokeRect(x, y, dw, dh)

        // Minimal video play triangle badge
        if (f?.isVideo && Math.min(dw, dh) >= 20) {
          const r = Math.min(8, Math.max(4, Math.min(dw, dh) * 0.1))
          const bx = x + r + 3
          const by = y + dh - r - 3
          ctx.fillStyle = 'rgba(0,0,0,0.6)'
          ctx.beginPath()
          ctx.arc(bx, by, r, 0, Math.PI * 2)
          ctx.fill()
          ctx.fillStyle = '#fff'
          ctx.beginPath()
          ctx.moveTo(bx - r * 0.3, by - r * 0.45)
          ctx.lineTo(bx + r * 0.5, by)
          ctx.lineTo(bx - r * 0.3, by + r * 0.45)
          ctx.closePath()
          ctx.fill()
        }
      } else {
        ctx.fillStyle = clr
        ctx.globalAlpha = alpha * 0.75
        ctx.beginPath()
        ctx.arc(sx, sy, Math.max(2.5, ds * 0.2), 0, Math.PI * 2)
        ctx.fill()
        ctx.globalAlpha = 1
      }

      if (this.failedIndices.has(i) && this.failedIndices.size < pts.length && ds >= 14) {
        ctx.fillStyle = '#dc2626'
        ctx.beginPath()
        ctx.arc(sx + ds * 0.42, sy - ds * 0.42, 5, 0, Math.PI * 2)
        ctx.fill()
      }
    }

    if (useFull) {
      let pendingBytes = 0
      for (const [k, job] of this.fullPending) {
        if (job.frame !== this.frameCounter) this.fullPending.delete(k)
        else pendingBytes += job.px * job.px * 4
      }
      for (const [idx, px] of fullMisses) {
        const need = px * px * 4
        this.evictFullTiles(FULL_TILE_BUDGET - pendingBytes - need)
        if (this.fullBytes + pendingBytes + need > FULL_TILE_BUDGET) break
        this.requestFullTile(idx, px)
        pendingBytes += need
      }
    } else if (this.fullTiles.size > 0) {
      this.clearFullTiles()
    }
  }

  private hitTest(clientX: number, clientY: number): number | null {
    const rect = this.canvas.getBoundingClientRect()
    const x = clientX - rect.left
    const y = clientY - rect.top
    const s = this.camera.scale
    const cxW = rect.width / 2
    const cyW = rect.height / 2
    const half = Math.max(12, (THUMB_WORLD * s) / 2)

    let best: number | null = null
    let bestD = Infinity
    for (let i = 0; i < this.displayed.length; i++) {
      const sx = (this.displayed[i][0] - this.camera.x) * s + cxW
      const sy = (this.displayed[i][1] - this.camera.y) * s + cyW
      if (Math.abs(x - sx) <= half && Math.abs(y - sy) <= half) {
        const d = (x - sx) ** 2 + (y - sy) ** 2
        if (d < bestD) {
          bestD = d
          best = i
        }
      }
    }
    return best
  }

  private zoomAt(factor: number, screenX: number, screenY: number): void {
    const vw = this.canvas.clientWidth
    const vh = this.canvas.clientHeight
    const wx = (screenX - vw / 2) / this.camera.scale + this.camera.x
    const wy = (screenY - vh / 2) / this.camera.scale + this.camera.y
    this.camera.scale = Math.min(20, Math.max(0.015, this.camera.scale * factor))
    this.camera.x = wx - (screenX - vw / 2) / this.camera.scale
    this.camera.y = wy - (screenY - vh / 2) / this.camera.scale
    this.scheduleRender()
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => this.resize())

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault()
        const rect = this.canvas.getBoundingClientRect()
        const factor = Math.exp(-e.deltaY * 0.0018)
        this.zoomAt(factor, e.clientX - rect.left, e.clientY - rect.top)
      },
      { passive: false }
    )

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId)
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (this.pointers.size === 1) {
        this.dragStart = { x: e.clientX, y: e.clientY }
        this.dragged = false
      } else if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()]
        this.pinchDist = Math.hypot(b.x - a.x, b.y - a.y)
        this.pinchMid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
        this.dragged = true
      }
    })

    this.canvas.addEventListener('pointermove', (e) => {
      const prev = this.pointers.get(e.pointerId)
      if (!prev) return
      const dx = e.clientX - prev.x
      const dy = e.clientY - prev.y
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })

      if (this.pointers.size === 1) {
        if (this.dragStart && Math.hypot(e.clientX - this.dragStart.x, e.clientY - this.dragStart.y) > 5) {
          this.dragged = true
        }
        this.camera.x -= dx / this.camera.scale
        this.camera.y -= dy / this.camera.scale
        this.scheduleRender()
      } else if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()]
        const dist = Math.hypot(b.x - a.x, b.y - a.y)
        const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
        const rect = this.canvas.getBoundingClientRect()
        if (this.pinchDist > 0) {
          this.zoomAt(dist / this.pinchDist, mid.x - rect.left, mid.y - rect.top)
        }
        this.camera.x -= (mid.x - this.pinchMid.x) / this.camera.scale
        this.camera.y -= (mid.y - this.pinchMid.y) / this.camera.scale
        this.pinchDist = dist
        this.pinchMid = mid
        this.scheduleRender()
      }
    })

    const endPointer = (e: PointerEvent) => {
      const wasSingleTap = this.pointers.size === 1 && !this.dragged
      this.pointers.delete(e.pointerId)
      if (this.pointers.size < 2) this.pinchDist = 0
      if (wasSingleTap) {
        const hit = this.hitTest(e.clientX, e.clientY)
        if (hit !== null) {
          this.selectedIndex = hit
          this.scheduleRender()
          this.onSelect?.(hit)
        }
      }
    }
    this.canvas.addEventListener('pointerup', endPointer)
    this.canvas.addEventListener('pointercancel', endPointer)
  }
}
