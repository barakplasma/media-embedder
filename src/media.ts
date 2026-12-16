/**
 * Native media utilities: fast longest-edge bounded decoding, multi-frame video sampling,
 * parallel directory walking, vector normalization, and lightweight concurrency pooling.
 */

import type { PhotoFile } from './types'

const IMAGE_EXTS = new Set([
  'jpg',
  'jpeg',
  'png',
  'gif',
  'webp',
  'avif',
  'bmp',
  'tiff',
  'tif',
  'heic',
  'heif'
])
const VIDEO_EXTS = new Set(['mp4', 'webm', 'mov'])

export function isVideoName(name: string): boolean {
  const ext = name.split('.').pop()?.toLowerCase() ?? ''
  return VIDEO_EXTS.has(ext)
}

export function isSupportedMedia(name: string): boolean {
  const ext = name.split('.').pop()?.toLowerCase() ?? ''
  return IMAGE_EXTS.has(ext) || VIDEO_EXTS.has(ext)
}

/** Folder-independent cache key: basename + size + lastModified. */
export function makeCacheKey(file: Pick<PhotoFile, 'name' | 'size' | 'lastModified'>): string {
  const basename = file.name.split('/').pop() || file.name
  return `${basename}:${file.size}:${file.lastModified}`
}

/** L2-normalize to a unit Float32Array. */
export function l2normalize(arr: ArrayLike<number>): Float32Array {
  const len = arr.length
  let sum = 0
  for (let i = 0; i < len; i++) sum += arr[i] * arr[i]
  const inv = 1 / (Math.sqrt(sum) || 1)
  const out = new Float32Array(len)
  for (let i = 0; i < len; i++) out[i] = arr[i] * inv
  return out
}

/** Minimal native concurrency limiter (replaces p-limit). */
export function createLimiter(concurrency: number) {
  let active = 0
  const queue: (() => void)[] = []
  const next = () => {
    active--
    const fn = queue.shift()
    if (fn) fn()
  }
  return async <T>(task: () => Promise<T>): Promise<T> => {
    if (active >= concurrency) {
      await new Promise<void>((resolve) => queue.push(resolve))
    }
    active++
    try {
      return await task()
    } finally {
      next()
    }
  }
}

export const videoDecodeLimit = createLimiter(4)

/**
 * Decode an image File with its LONGEST edge bounded by `maxEdge`.
 * Uses hardware DCT downsampling via `resizeWidth` first (never decodes a full 48 MP
 * original into RAM), then constrains height only if the photo is a tall portrait.
 */
export async function decodeBoundedBitmap(
  file: Blob,
  maxEdge: number,
  quality: ResizeQuality = 'medium'
): Promise<ImageBitmap> {
  const first = await createImageBitmap(file, {
    resizeWidth: maxEdge,
    resizeQuality: quality
  })
  if (first.height <= maxEdge) return first
  try {
    return await createImageBitmap(first, {
      resizeHeight: maxEdge,
      resizeQuality: quality
    })
  } finally {
    first.close()
  }
}

/** Interior video timestamps (skips black first/last frames). */
export function frameTimestamps(duration: number, n: number): number[] {
  const count = Math.max(1, Math.floor(n))
  if (!Number.isFinite(duration) || duration <= 0) return new Array(count).fill(0)
  if (count === 1) return [Math.min(1.0, duration / 2)]
  const out: number[] = []
  for (let i = 1; i <= count; i++) out.push((duration * i) / (count + 1))
  return out
}

/**
 * Extract `n` frames from a video using ONE `<video>` element with proper WebMediaPlayer teardown.
 */
export function extractVideoFrames(file: File, n: number, maxEdge: number, timeoutMs = 45_000): Promise<ImageBitmap[]> {
  return videoDecodeLimit(
    () =>
      new Promise<ImageBitmap[]>((resolve) => {
        const video = document.createElement('video')
        video.preload = 'metadata'
        video.muted = true
        video.playsInline = true
        const url = URL.createObjectURL(file)
        const frames: ImageBitmap[] = []
        let timestamps: number[] = []
        let cursor = 0
        let settled = false
        let probing = false

        const cleanup = () => {
          video.onloadedmetadata = null
          video.onseeked = null
          video.onerror = null
          URL.revokeObjectURL(url)
          video.pause()
          video.src = ''
          video.load()
        }

        const finish = () => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          cleanup()
          resolve(frames)
        }

        const startSampling = () => {
          const dur = Number.isFinite(video.duration) ? video.duration : 0
          timestamps = frameTimestamps(dur, n)
          video.currentTime = timestamps[0]
        }

        video.onloadedmetadata = () => {
          if (video.duration === Infinity && n > 1) {
            probing = true
            video.currentTime = 1e101
            return
          }
          startSampling()
        }

        video.onseeked = async () => {
          if (probing) {
            probing = false
            startSampling()
            return
          }
          try {
            const vw = video.videoWidth || maxEdge
            const vh = video.videoHeight || maxEdge
            const opts: ImageBitmapOptions =
              vw >= vh
                ? { resizeWidth: Math.min(vw, maxEdge), resizeQuality: 'medium' }
                : { resizeHeight: Math.min(vh, maxEdge), resizeQuality: 'medium' }
            frames.push(await createImageBitmap(video, opts))
          } catch {
            /* skip a single bad seek */
          }
          cursor++
          if (cursor >= timestamps.length) {
            finish()
            return
          }
          video.currentTime = timestamps[cursor]
        }

        video.onerror = () => finish()
        const timer = setTimeout(finish, timeoutMs)
        video.src = url
      })
  )
}

/** Parallel directory walk using native File System Access API. */
export async function collectDirectoryFiles(
  dirHandle: FileSystemDirectoryHandle,
  onProgress?: (count: number) => void
): Promise<PhotoFile[]> {
  const refs: { name: string; handle: FileSystemFileHandle }[] = []

  async function walk(handle: FileSystemDirectoryHandle, prefix: string) {
    for await (const [name, entry] of handle as unknown as AsyncIterable<[string, FileSystemHandle]>) {
      if (name.startsWith('.')) continue
      if (entry.kind === 'directory') {
        await walk(entry as FileSystemDirectoryHandle, `${prefix}${name}/`)
      } else if (isSupportedMedia(name)) {
        refs.push({ name: `${prefix}${name}`, handle: entry as FileSystemFileHandle })
      }
    }
  }

  await walk(dirHandle, '')

  const limit = createLimiter(64)
  let done = 0
  return Promise.all(
    refs.map((ref) =>
      limit(async () => {
        const file = await ref.handle.getFile()
        if (++done % 1000 === 0) onProgress?.(done)
        return {
          name: ref.name,
          size: file.size,
          lastModified: file.lastModified,
          file,
          isVideo: isVideoName(ref.name)
        }
      })
    )
  )
}

/** Convert FileList (mobile / fallback input) into PhotoFile[]. */
export function collectInputFiles(fileList: FileList): PhotoFile[] {
  const out: PhotoFile[] = []
  for (let i = 0; i < fileList.length; i++) {
    const file = fileList[i]
    const name = file.webkitRelativePath || file.name
    if (!isSupportedMedia(name)) continue
    out.push({
      name,
      size: file.size,
      lastModified: file.lastModified,
      file,
      isVideo: isVideoName(name)
    })
  }
  return out
}

/** Browser JS heap free ratio (Chrome/Edge), or null when unavailable. */
export function getHeapFreeRatio(): number | null {
  const m = (performance as Performance & { memory?: { jsHeapSizeLimit: number; usedJSHeapSize: number } }).memory
  if (!m?.jsHeapSizeLimit) return null
  return Math.max(0, (m.jsHeapSizeLimit - m.usedJSHeapSize) / m.jsHeapSizeLimit)
}

export function getHeapMB(): { used: number; limit: number } | null {
  const m = (performance as Performance & { memory?: { jsHeapSizeLimit: number; usedJSHeapSize: number } }).memory
  return m?.jsHeapSizeLimit ? { used: m.usedJSHeapSize / 1048576, limit: m.jsHeapSizeLimit / 1048576 } : null
}
