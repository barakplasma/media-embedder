/**
 * Native <dialog> full-screen media viewer.
 * Lazily creates ONE objectURL for the active item and revokes it immediately on switch/close.
 * Supports spatial neighbor stepping (arrows/WASD/buttons/swipe), chronological N/P, and Find Similar.
 */

import { getNextImageInDirection } from './compute'
import type { PhotoFile, Point } from './types'

export class MediaViewer {
  private dialog: HTMLDialogElement
  private img: HTMLImageElement
  private video: HTMLVideoElement
  private filenameEl: HTMLElement
  private metaEl: HTMLElement
  private similarBtn: HTMLButtonElement
  private activeUrl: string | null = null
  private activeIndex: number | null = null
  private files: PhotoFile[] = []
  private points: readonly Point[] = []
  private chronoOrder: number[] = []
  private loopVideos = true
  private touchStart: { x: number; y: number } | null = null

  public onIndexChange: ((index: number) => void) | null = null
  public onFindSimilar: ((index: number) => void) | null = null

  constructor() {
    this.dialog = document.getElementById('viewer-modal') as HTMLDialogElement
    this.img = document.getElementById('viewer-img') as HTMLImageElement
    this.video = document.getElementById('viewer-video') as HTMLVideoElement
    this.filenameEl = document.getElementById('viewer-filename')!
    this.metaEl = document.getElementById('viewer-meta')!
    this.similarBtn = document.getElementById('viewer-similar-btn') as HTMLButtonElement

    document.getElementById('viewer-close')!.addEventListener('click', () => this.close())
    document.getElementById('viewer-nav-left')!.addEventListener('click', () => this.stepSpatial('left'))
    document.getElementById('viewer-nav-right')!.addEventListener('click', () => this.stepSpatial('right'))
    document.getElementById('viewer-nav-up')!.addEventListener('click', () => this.stepSpatial('up'))
    document.getElementById('viewer-nav-down')!.addEventListener('click', () => this.stepSpatial('down'))
    document.getElementById('viewer-prev-btn')!.addEventListener('click', () => this.stepChrono(-1))
    document.getElementById('viewer-next-btn')!.addEventListener('click', () => this.stepChrono(1))

    this.similarBtn.addEventListener('click', () => {
      if (this.activeIndex === null) return
      const idx = this.activeIndex
      this.close()
      this.onFindSimilar?.(idx)
    })

    // Click backdrop to close
    this.dialog.addEventListener('click', (e) => {
      if (e.target === this.dialog) this.close()
    })

    this.dialog.addEventListener('close', () => this.releaseMedia())

    // Keyboard shortcuts while viewer is open
    this.dialog.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
        e.preventDefault()
        this.stepSpatial('left')
      } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
        e.preventDefault()
        this.stepSpatial('right')
      } else if (e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W') {
        e.preventDefault()
        this.stepSpatial('up')
      } else if (e.key === 'ArrowDown' || e.key === 's' || e.key === 'S') {
        e.preventDefault()
        this.stepSpatial('down')
      } else if (e.key === 'n' || e.key === 'N') {
        e.preventDefault()
        this.stepChrono(1)
      } else if (e.key === 'p' || e.key === 'P') {
        e.preventDefault()
        this.stepChrono(-1)
      }
    })

    // Mobile swipe gestures on viewer stage
    const stage = document.getElementById('viewer-stage')!
    stage.addEventListener('touchstart', (e) => {
      if (e.touches.length === 1) {
        this.touchStart = { x: e.touches[0].clientX, y: e.touches[0].clientY }
      }
    })
    stage.addEventListener('touchend', (e) => {
      if (!this.touchStart || e.changedTouches.length !== 1) return
      const dx = e.changedTouches[0].clientX - this.touchStart.x
      const dy = e.changedTouches[0].clientY - this.touchStart.y
      this.touchStart = null
      if (Math.hypot(dx, dy) < 48) return
      if (Math.abs(dx) >= Math.abs(dy)) this.stepSpatial(dx > 0 ? 'left' : 'right')
      else this.stepSpatial(dy > 0 ? 'up' : 'down')
    })
  }

  setData(files: PhotoFile[], points: readonly Point[], hasVectors: boolean): void {
    this.files = files
    this.points = points
    this.chronoOrder = files.map((_, i) => i).sort((a, b) => files[a].lastModified - files[b].lastModified)
    this.similarBtn.hidden = !hasVectors
  }

  setLoopVideos(loop: boolean): void {
    this.loopVideos = loop
    this.video.loop = loop
  }

  isOpen(): boolean {
    return this.dialog.open
  }

  open(index: number): void {
    const f = this.files[index]
    if (!f) return
    this.releaseMedia()
    this.activeIndex = index
    this.activeUrl = URL.createObjectURL(f.file)

    if (f.isVideo) {
      this.img.hidden = true
      this.img.removeAttribute('src')
      this.video.hidden = false
      this.video.loop = this.loopVideos
      this.video.src = this.activeUrl
      void this.video.play().catch(() => {})
    } else {
      this.video.hidden = true
      this.img.hidden = false
      this.img.src = this.activeUrl
    }

    const sizeMB = (f.size / (1024 * 1024)).toFixed(f.size >= 1024 * 1024 ? 1 : 2)
    const dt = new Date(f.lastModified).toLocaleDateString()
    this.filenameEl.textContent = f.name
    this.metaEl.textContent = `${sizeMB} MB · ${dt}`
    this.onIndexChange?.(index)

    if (!this.dialog.open) this.dialog.showModal()
  }

  close(): void {
    if (this.dialog.open) this.dialog.close()
    this.releaseMedia()
    this.activeIndex = null
  }

  private releaseMedia(): void {
    this.video.pause()
    this.video.removeAttribute('src')
    this.video.load()
    this.img.removeAttribute('src')
    if (this.activeUrl) {
      URL.revokeObjectURL(this.activeUrl)
      this.activeUrl = null
    }
  }

  private stepSpatial(dir: 'left' | 'right' | 'up' | 'down'): void {
    if (this.activeIndex === null || this.points.length <= 1) return
    const next = getNextImageInDirection(this.activeIndex, this.points, dir)
    if (next !== this.activeIndex) this.open(next)
  }

  private stepChrono(delta: 1 | -1): void {
    if (this.activeIndex === null || this.chronoOrder.length <= 1) return
    const pos = this.chronoOrder.indexOf(this.activeIndex)
    const nextPos = (pos + delta + this.chronoOrder.length) % this.chronoOrder.length
    this.open(this.chronoOrder[nextPos])
  }
}
