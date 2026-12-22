/**
 * Main-thread inference facade and high-throughput pipelined embedding runner.
 *
 * Key optimizations:
 * 1. Single upfront batched IndexedDB read (cached 10k-photo folders load in milliseconds).
 * 2. Double-buffered decode-ahead pipeline: decodes item `i + 1` concurrently while the
 *    worker executes GPU/NPU/WASM inference on item `i` (eliminating idle GPU bubbles).
 * 3. Remote API feeds full concurrency chunks (32 items -> 4 parallel requests of 8).
 */

import { cacheGetBatch, cachePutBatch } from './db'
import { decodeBoundedBitmap, extractVideoFrames, getHeapFreeRatio, makeCacheKey } from './media'
import { cachePrefixFor, GEMMA_FRAME_PX, getGemmaConfig, normalizeModelHost } from './models'
import {
  describeOpenAIError,
  embedImages,
  imageToDataURL,
  probeDimension,
  type OpenAICompatConfig
} from './openaiCompat'
import { reportGpuFailure, reportPerformanceMetric } from './sentry'
import type {
  CacheKey,
  EmbedProfile,
  InferenceDevice,
  ModelId,
  PhotoFile,
  WorkerRequest,
  WorkerResponse
} from './types'

export type LoadProgress = (pct: number, file: string) => void

interface Pending {
  resolve: (value: never) => void
  reject: (err: Error) => void
}

let worker: Worker | null = null
let nextId = 1
const pending = new Map<number, Pending>()
let onLoadProgress: LoadProgress | null = null
let loadedModel: ModelId | null = null
let loadedDevice: InferenceDevice | 'remote' = 'wasm'
let loadedDim = 768

const loadedBytes = new Map<string, number>()
const totalBytes = new Map<string, number>()
let expectedBytes = 0

function crashWorker(message: string): void {
  const err = new Error(message)
  for (const [, p] of pending) p.reject(err)
  pending.clear()
  try {
    worker?.terminate()
  } catch {
    /* ignore */
  }
  worker = null
  loadedModel = null
}

function ensureWorker(): Worker {
  if (worker) return worker
  worker = new Worker(new URL('./embedWorker.ts', import.meta.url), { type: 'module' })
  worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
    const msg = event.data
    if (msg.type === 'progress') {
      if (msg.total > 0) totalBytes.set(msg.file, msg.total)
      loadedBytes.set(msg.file, msg.loaded)
      let done = 0
      let seen = 0
      for (const v of loadedBytes.values()) done += v
      for (const v of totalBytes.values()) seen += v
      const denom = Math.max(seen, expectedBytes)
      const pct = denom > 0 ? Math.min(99, (done / denom) * 100) : 0
      onLoadProgress?.(pct, msg.file)
      return
    }

    const entry = pending.get(msg.id)
    if (!entry) return
    pending.delete(msg.id)

    if (msg.type === 'error') {
      const err = new Error(msg.message)
      err.name = msg.name
      entry.reject(err)
    } else {
      entry.resolve(msg as never)
    }
  })
  worker.addEventListener('error', (e) => crashWorker(e.message || 'Inference worker crashed'))
  worker.addEventListener('messageerror', () => crashWorker('Inference worker message decode failed'))
  return worker
}

function send<T extends WorkerResponse>(req: WorkerRequest, transfer: Transferable[] = []): Promise<T> {
  const w = ensureWorker()
  return new Promise<T>((resolve, reject) => {
    pending.set(req.id, { resolve: resolve as (v: never) => void, reject })
    w.postMessage(req, transfer)
  })
}

export function getActiveDevice(): InferenceDevice | 'remote' {
  return loadedDevice
}

export function getActiveDim(): number {
  return loadedDim
}

export function getLoadedModel(): ModelId | null {
  return loadedModel
}

/** Terminate the inference worker completely, reclaiming WASM linear memory and GPU buffers. */
export function disposeEmbedder(): void {
  if (worker) {
    try {
      worker.postMessage({ type: 'dispose', id: nextId++ } satisfies WorkerRequest)
    } catch {
      /* ignore */
    }
    worker.terminate()
    worker = null
  }
  for (const [, p] of pending) p.reject(new Error('Embedder disposed'))
  pending.clear()
  loadedBytes.clear()
  totalBytes.clear()
  loadedModel = null
}

/** Load local worker model or probe remote OpenAI-compatible endpoint. */
export async function loadEmbedder(
  model: ModelId,
  opts: {
    profile: EmbedProfile
    remoteHost: string
    openai?: OpenAICompatConfig
    onProgress?: LoadProgress
  }
): Promise<{ device: InferenceDevice | 'remote'; dim: number }> {
  if (model === 'openai') {
    disposeEmbedder()
    if (!opts.openai?.baseUrl || !opts.openai?.model) {
      throw new Error('Configure Remote Endpoint Base URL and Model in Settings first.')
    }
    opts.onProgress?.(20, opts.openai.model)
    const dim = await probeDimension(opts.openai)
    loadedModel = 'openai'
    loadedDevice = 'remote'
    loadedDim = dim
    opts.onProgress?.(100, opts.openai.model)
    return { device: 'remote', dim }
  }

  if (loadedModel === model && worker) {
    return { device: loadedDevice, dim: loadedDim }
  }

  const host = normalizeModelHost(opts.remoteHost)
  const gemma = model === 'embeddinggemma2' ? getGemmaConfig(opts.profile) : undefined
  onLoadProgress = opts.onProgress ?? null
  loadedBytes.clear()
  totalBytes.clear()
  expectedBytes = (gemma ? gemma.downloadMB : model === 'sapiens2-fp16' ? 229 : 116) * 1024 * 1024

  try {
    const res = await send<Extract<WorkerResponse, { type: 'loaded' }>>({
      type: 'load',
      id: nextId++,
      model,
      remoteHost: host,
      gemma
    })
    loadedModel = model
    loadedDevice = res.device
    loadedDim = res.dim
    opts.onProgress?.(100, model)
    return { device: res.device, dim: res.dim }
  } finally {
    onLoadProgress = null
  }
}

async function embedOneInWorker(frames: ImageBitmap[]): Promise<Float32Array> {
  const res = await send<Extract<WorkerResponse, { type: 'embedded' }>>(
    { type: 'embed', id: nextId++, frames },
    frames
  )
  return res.vector
}

function decodeForLocalModel(file: PhotoFile, model: Exclude<ModelId, 'openai'>, profile: EmbedProfile): Promise<ImageBitmap[]> {
  const maxEdge = model === 'embeddinggemma2' ? GEMMA_FRAME_PX : 1024
  if (file.isVideo) {
    const framesCount = model === 'embeddinggemma2' ? getGemmaConfig(profile).framesPerVideo : 3
    return extractVideoFrames(file.file, framesCount, maxEdge)
  }
  return decodeBoundedBitmap(file.file, maxEdge, 'medium').then((b) => [b])
}

export interface PauseController {
  isPaused: () => boolean
  waitWhilePaused: (signal?: AbortSignal) => Promise<void>
}

export interface EmbedRunOptions {
  model: ModelId
  profile: EmbedProfile
  openai?: OpenAICompatConfig & { maxImageWidth: number }
  signal?: AbortSignal
  pause?: PauseController
  minFreeHeapRatio?: number
  /** Skip returning vectors (used by Overnight mode to keep RAM flat on 50k+ libraries). */
  discardVectors?: boolean
  onProgress?: (info: {
    done: number
    total: number
    cached: number
    failed: number
    rate: number
    etaSec: number
  }) => void
  onErrorToast?: (msg: string) => void
}

export interface EmbedRunResult {
  vectors: Float32Array[]
  failedIndices: Set<number>
  stopReason: 'ok' | 'aborted' | 'gpu-lost' | 'low-memory'
  cachedCount: number
  embeddedCount: number
}

/**
 * High-speed pipelined embedding for a list of files.
 * - Reads all cached vectors in ONE upfront batched IndexedDB pass.
 * - Pipelines image decoding with worker GPU/NPU execution (double-buffered).
 * - Saturates all 4 concurrent HTTP slots on Remote API mode.
 */
export async function embedFilesPipelined(
  files: PhotoFile[],
  opts: EmbedRunOptions
): Promise<EmbedRunResult> {
  const { model, profile, signal, pause, minFreeHeapRatio = 0.18, discardVectors = false } = opts
  const prefix = cachePrefixFor(model, profile, {
    baseUrl: opts.openai?.baseUrl ?? '',
    model: opts.openai?.model ?? '',
    maxImageWidth: opts.openai?.maxImageWidth ?? 384
  })

  const keys: CacheKey[] = files.map((f) => `${prefix}${makeCacheKey(f)}`)
  const vectors: Float32Array[] = discardVectors ? [] : new Array<Float32Array>(files.length)
  const failedIndices = new Set<number>()
  const dim = loadedDim

  // 1. Single upfront batched IndexedDB lookup (instant on cached folders!)
  const cached = await cacheGetBatch(keys)
  const missIndices: number[] = []
  let cachedCount = 0

  for (let i = 0; i < files.length; i++) {
    const v = cached[i]
    if (v && v.length === dim) {
      cachedCount++
      if (!discardVectors) vectors[i] = v
    } else {
      missIndices.push(i)
    }
  }

  let done = cachedCount
  let embeddedCount = 0
  let stopReason: EmbedRunResult['stopReason'] = 'ok'
  const startMs = performance.now()
  let pausedMs = 0

  const emitProgress = () => {
    const elapsedSec = Math.max(0, performance.now() - startMs - pausedMs) / 1000
    const newlyDone = done - cachedCount
    const rate = elapsedSec > 1.5 && newlyDone > 0 ? newlyDone / elapsedSec : 0
    const etaSec = rate > 0 ? (files.length - done) / rate : NaN
    opts.onProgress?.({ done, total: files.length, cached: cachedCount, failed: failedIndices.size, rate, etaSec })
  }

  emitProgress()
  if (missIndices.length === 0) {
    return { vectors, failedIndices, stopReason: 'ok', cachedCount, embeddedCount: 0 }
  }

  // Ask the browser not to evict cached vectors under storage pressure.
  void navigator.storage?.persist?.().catch(() => {})

  const writeQueue: [CacheKey, Float32Array][] = []
  let lastFlush = performance.now()
  const flush = async (force = false) => {
    if (writeQueue.length === 0) return
    if (force || writeQueue.length >= 32 || performance.now() - lastFlush > 2000) {
      const batch = writeQueue.splice(0)
      await cachePutBatch(batch)
      lastFlush = performance.now()
    }
  }

  const waitIfPaused = async (): Promise<boolean> => {
    if (!pause?.isPaused()) return !signal?.aborted
    await flush(true)
    const pStart = performance.now()
    await pause.waitWhilePaused(signal)
    pausedMs += performance.now() - pStart
    return !signal?.aborted
  }

  const zero = () => new Float32Array(dim)

  // 2A. Remote OpenAI-Compatible API: full 4x concurrent batching (32 images -> 4 parallel requests of 8)
  if (model === 'openai') {
    const cfg = opts.openai!
    const CHUNK = 32
    const reportedKinds = new Set<string>()

    for (let pos = 0; pos < missIndices.length; pos += CHUNK) {
      if (!(await waitIfPaused()) || signal?.aborted) {
        stopReason = 'aborted'
        break
      }
      const slice = missIndices.slice(pos, pos + CHUNK)
      const encoded: { idx: number; url: string }[] = []

      await Promise.all(
        slice.map(async (idx) => {
          const f = files[idx]
          try {
            if (f.isVideo) {
              const [frame] = await extractVideoFrames(f.file, 1, cfg.maxImageWidth)
              if (!frame) throw new Error('Could not decode video frame')
              try {
                encoded.push({ idx, url: await imageToDataURL(frame, cfg.maxImageWidth) })
              } finally {
                frame.close()
              }
            } else {
              encoded.push({ idx, url: await imageToDataURL(f.file, cfg.maxImageWidth) })
            }
          } catch {
            failedIndices.add(idx)
            if (!discardVectors) vectors[idx] = zero()
            done++
          }
        })
      )

      if (encoded.length > 0) {
        const got: Float32Array[] = []
        try {
          await embedImages(
            cfg,
            encoded.map((e) => e.url),
            signal,
            (start, vecs) => vecs.forEach((v, j) => (got[start + j] = v))
          )
        } catch (err) {
          const kind = (err as { kind?: string }).kind ?? 'unknown'
          if (!signal?.aborted && !reportedKinds.has(kind)) {
            reportedKinds.add(kind)
            opts.onErrorToast?.(describeOpenAIError(err))
          }
        }
        for (let j = 0; j < encoded.length; j++) {
          const idx = encoded[j].idx
          const v = got[j]
          if (v) {
            writeQueue.push([keys[idx], v])
            embeddedCount++
          } else {
            failedIndices.add(idx)
          }
          if (!discardVectors) vectors[idx] = v ?? zero()
          done++
        }
        if (signal?.aborted) {
          stopReason = 'aborted'
          break
        }
      }

      // Remote vectors cost an API call: persist every chunk so a reload can't drop them.
      await flush(true)
      emitProgress()
    }

    await flush(true)
    reportPerformanceMetric(model, 'remote', embeddedCount, (performance.now() - startMs) / 1000)
    return { vectors, failedIndices, stopReason, cachedCount, embeddedCount }
  }

  // 2B. Local Worker (EmbeddingGemma 2 / Sapiens2): Double-buffered decode-ahead pipeline!
  const startDecode = (mPos: number): Promise<ImageBitmap[] | null> => {
    const idx = missIndices[mPos]
    return decodeForLocalModel(files[idx], model, profile).catch(() => null)
  }

  let nextDecodePromise: Promise<ImageBitmap[] | null> | null = startDecode(0)
  let firstErrorReason = ''

  for (let mPos = 0; mPos < missIndices.length; mPos++) {
    if (!(await waitIfPaused()) || signal?.aborted) {
      // Clean up pre-decoded bitmaps before breaking
      const leftover = await nextDecodePromise
      if (leftover) for (const b of leftover) b.close()
      stopReason = 'aborted'
      break
    }

    const idx = missIndices[mPos]
    const frames = await nextDecodePromise

    // Immediately kick off decode for item mPos + 1 so it overlaps 100% with GPU/NPU/WASM inference!
    nextDecodePromise = mPos + 1 < missIndices.length ? startDecode(mPos + 1) : null

    if (!frames || frames.length === 0) {
      failedIndices.add(idx)
      if (!discardVectors) vectors[idx] = zero()
      done++
      emitProgress()
      continue
    }

    try {
      const vec = await embedOneInWorker(frames)
      if (!discardVectors) vectors[idx] = vec
      writeQueue.push([keys[idx], vec])
      embeddedCount++
      done++
    } catch (err) {
      const msg = (err as Error)?.message ?? String(err)
      firstErrorReason ||= msg
      failedIndices.add(idx)
      if (!discardVectors) vectors[idx] = zero()
      done++

      if (/device[^.]*\blost|DEVICE_LOST/i.test(msg)) {
        // Clean up any queued pre-decoded bitmaps
        const leftover = await nextDecodePromise
        if (leftover) for (const b of leftover) b.close()
        await flush(true)
        await reportGpuFailure(model, done, files.length, msg)
        stopReason = 'gpu-lost'
        break
      }
    }

    await flush()
    emitProgress()

    const freeRatio = getHeapFreeRatio()
    if (freeRatio !== null && freeRatio < minFreeHeapRatio) {
      const leftover = await nextDecodePromise
      if (leftover) for (const b of leftover) b.close()
      await flush(true)
      stopReason = 'low-memory'
      break
    }
  }

  await flush(true)

  if (failedIndices.size > 0 && firstErrorReason) {
    console.error(`Embedding failed for ${failedIndices.size}/${files.length} files (${model}): ${firstErrorReason}`)
  }
  reportPerformanceMetric(model, loadedDevice, embeddedCount, (performance.now() - startMs) / 1000)

  return { vectors, failedIndices, stopReason, cachedCount, embeddedCount }
}
