/**
 * Unified Inference Web Worker — runs BOTH EmbeddingGemma 2 (WebGPU / WebNN)
 * and Sapiens2 (WebGPU / multithreaded WASM) completely off the main thread.
 *
 * Key performance fixes over the previous codebase:
 * 1. Sapiens2 runs off the main thread (never freezes UI) and fixes the broken
 *    `maxStorageBufferBindingSize < modelBuffer.byteLength` check that falsely
 *    kicked mobile/integrated GPUs onto slow WASM.
 * 2. Sapiens2 preserves aspect ratio via centered letterboxing on ImageNet mean gray
 *    instead of stretching landscape/square photos of people.
 * 3. Reuses ONE `{ willReadFrequently: true }` OffscreenCanvas per backend and avoids
 *    redundant Uint8ClampedArray copies on every image/frame.
 * 4. Skips wasted EmbeddingGemma 2 text-encoder warm-up (visual clustering first).
 */

import * as ort from 'onnxruntime-web'
import { AutoConfig, AutoModel, AutoProcessor, RawImage, RawVideo, env } from '@huggingface/transformers'
import { l2normalize } from './media'
import type { EmbeddingGemmaConfig, InferenceDevice, ModelId, WorkerRequest, WorkerResponse } from './types'

// Configure Transformers.js + ONNX Runtime WASM CDN paths (ort-wasm* excluded from dist)
env.allowLocalModels = false
env.allowRemoteModels = true
env.useBrowserCache = true

const tfWasm = env.backends.onnx.wasm
const tfOrtVer = env.backends.onnx.versions?.web
if (tfWasm && tfOrtVer) {
  tfWasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${tfOrtVer}/dist/`
  tfWasm.numThreads = self.crossOriginIsolated ? navigator.hardwareConcurrency || 4 : 1
}

ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`
ort.env.wasm.numThreads = self.crossOriginIsolated ? navigator.hardwareConcurrency || 4 : 1
ort.env.logLevel = 'error'

// ── Sapiens2 Constants & Reusable Buffers ────────────────────────────────────
const SAPIENS_REPO = 'barakplasma/sapiens2-onnx/resolve/main'
const SAPIENS_CFG = {
  'sapiens2-fp16': { file: 'sapiens2_0.1b_fp16.onnx', cache: 'sapiens2-model-v2' },
  'sapiens2-int8': { file: 'sapiens2_0.1b_int8.onnx', cache: 'sapiens2-model-int8-v1' }
} as const

const SAPIENS_W = 768
const SAPIENS_H = 1024
const SAPIENS_PIXELS = SAPIENS_W * SAPIENS_H
// ImageNet mean RGB in 0-255 (~124, 116, 104) -> normalizes to 0.0 in letterbox padding!
const IMAGENET_MEAN_FILL = 'rgb(124, 116, 104)'
const R_SCALE = 1 / (255 * 0.229)
const R_OFF = 0.485 / 0.229
const G_SCALE = 1 / (255 * 0.224)
const G_OFF = 0.456 / 0.224
const B_SCALE = 1 / (255 * 0.225)
const B_OFF = 0.406 / 0.225

let sapiensCanvas: OffscreenCanvas | null = null
let sapiensCtx: OffscreenCanvasRenderingContext2D | null = null
let sapiensTensorBuf: Float32Array | null = null

// Reused canvas for EmbeddingGemma 2 RawImage conversion (avoids per-frame allocation)
let gemmaCanvas: OffscreenCanvas | null = null
let gemmaCtx: OffscreenCanvasRenderingContext2D | null = null

type GemmaProcessor = (
  text: string[] | null,
  images?: RawImage[][] | null,
  audio?: null,
  videos?: RawVideo[] | null,
  tokenizerOptions?: Record<string, unknown>
) => Promise<Record<string, unknown>>

type GemmaModel = ((inputs: Record<string, unknown>) => Promise<{
  sentence_embedding: { data: Float32Array; dims: number[] }
}>) & { dispose?: () => Promise<void> }

// ── Loaded State ─────────────────────────────────────────────────────────────
let activeModel: Exclude<ModelId, 'openai'> | null = null
let activeDevice: InferenceDevice = 'wasm'
let gemmaModel: GemmaModel | null = null
let gemmaProcessor: GemmaProcessor | null = null
let gemmaCfg: EmbeddingGemmaConfig | null = null
let sapiensSession: ort.InferenceSession | null = null

function post(msg: WorkerResponse, transfer: Transferable[] = []): void {
  ;(self as unknown as Worker).postMessage(msg, transfer)
}

function toError(err: unknown): { message: string; name: string } {
  const e = err as Error
  return { message: e?.message ?? String(err), name: e?.name ?? 'Error' }
}

/** Convert an ImageBitmap to RawImage reusing a single CPU-backed OffscreenCanvas. */
function bitmapToRaw(bitmap: ImageBitmap): RawImage {
  const w = bitmap.width
  const h = bitmap.height
  if (!gemmaCanvas || !gemmaCtx) {
    gemmaCanvas = new OffscreenCanvas(w, h)
    gemmaCtx = gemmaCanvas.getContext('2d', { willReadFrequently: true })
  } else if (gemmaCanvas.width !== w || gemmaCanvas.height !== h) {
    gemmaCanvas.width = w
    gemmaCanvas.height = h
  }
  if (!gemmaCtx) throw new Error('Worker: failed to create 2D context')
  gemmaCtx.drawImage(bitmap, 0, 0)
  const imageData = gemmaCtx.getImageData(0, 0, w, h)
  // Pass imageData.data directly (no redundant second Uint8ClampedArray copy).
  return new RawImage(imageData.data, w, h, 4)
}

/**
 * Aspect-preserving letterbox into 768x1024 on ImageNet mean gray, writing planar
 * normalized float32 directly into the reused tensor buffer (zero per-image alloc).
 */
function bitmapToSapiensTensor(bitmap: ImageBitmap): ort.Tensor {
  if (!sapiensCanvas || !sapiensCtx) {
    sapiensCanvas = new OffscreenCanvas(SAPIENS_W, SAPIENS_H)
    sapiensCtx = sapiensCanvas.getContext('2d', { willReadFrequently: true })
  }
  if (!sapiensCtx) throw new Error('Worker: failed to create Sapiens2 2D context')
  if (!sapiensTensorBuf) sapiensTensorBuf = new Float32Array(3 * SAPIENS_PIXELS)

  const scale = Math.min(SAPIENS_W / bitmap.width, SAPIENS_H / bitmap.height)
  const dw = Math.round(bitmap.width * scale)
  const dh = Math.round(bitmap.height * scale)
  const dx = (SAPIENS_W - dw) >> 1
  const dy = (SAPIENS_H - dh) >> 1

  sapiensCtx.fillStyle = IMAGENET_MEAN_FILL
  sapiensCtx.fillRect(0, 0, SAPIENS_W, SAPIENS_H)
  sapiensCtx.drawImage(bitmap, dx, dy, dw, dh)

  const data = sapiensCtx.getImageData(0, 0, SAPIENS_W, SAPIENS_H).data
  const buf = sapiensTensorBuf
  const p = SAPIENS_PIXELS
  const p2 = p * 2
  for (let i = 0, j = 0; i < p; i++, j += 4) {
    buf[i] = data[j] * R_SCALE - R_OFF
    buf[p + i] = data[j + 1] * G_SCALE - G_OFF
    buf[p2 + i] = data[j + 2] * B_SCALE - B_OFF
  }
  return new ort.Tensor('float32', buf, [1, 3, SAPIENS_H, SAPIENS_W])
}

async function fetchCachedOnnx(
  url: string,
  cacheKey: string,
  cacheName: string,
  fileLabel: string,
  reqId: number
): Promise<ArrayBuffer> {
  const cache = typeof caches !== 'undefined' ? await caches.open(cacheName).catch(() => null) : null
  const hit = await cache?.match(cacheKey)
  if (hit) {
    const buf = await hit.arrayBuffer()
    post({ type: 'progress', id: reqId, file: fileLabel, loaded: buf.byteLength, total: buf.byteLength })
    return buf
  }

  const res = await fetch(url)
  if (!res.ok) throw new Error(`Download failed (${res.status}): ${fileLabel}`)
  const total = Number(res.headers.get('content-length')) || 0

  if (!res.body || !total) {
    const buf = await res.arrayBuffer()
    void cache?.put(cacheKey, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {})
    return buf
  }

  let out = new Uint8Array(total)
  let loaded = 0
  const reader = res.body.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (loaded + value.byteLength > out.byteLength) {
      const grown = new Uint8Array(Math.max(out.byteLength * 2, loaded + value.byteLength))
      grown.set(out.subarray(0, loaded))
      out = grown
    }
    out.set(value, loaded)
    loaded += value.byteLength
    post({ type: 'progress', id: reqId, file: fileLabel, loaded, total })
  }

  const finalBuf = loaded === out.byteLength ? out.buffer : out.slice(0, loaded).buffer
  void cache
    ?.put(cacheKey, new Response(finalBuf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }))
    .catch(() => {})
  return finalBuf
}

async function loadSapiens2(id: number, variant: 'sapiens2-fp16' | 'sapiens2-int8', remoteHost: string): Promise<void> {
  const cfg = SAPIENS_CFG[variant]
  const canonicalUrl = `https://huggingface.co/${SAPIENS_REPO}/${cfg.file}`
  const downloadUrl = `${remoteHost}/${SAPIENS_REPO}/${cfg.file}`
  const modelBuffer = await fetchCachedOnnx(downloadUrl, canonicalUrl, cfg.cache, cfg.file, id)

  const sessionOpts: ort.InferenceSession.SessionOptions = {
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3
  }

  // FIX: Never compare single-binding `maxStorageBufferBindingSize` against total model file size!
  // Individual ViT-0.1B weight tensors are only a few MB and run cleanly on WebGPU adapters with 128 MB binding limits.
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null)
  if (adapter) {
    let gpuDevice: GPUDevice | null = null
    try {
      const maxBinding = adapter.limits.maxStorageBufferBindingSize
      const maxBuf = adapter.limits.maxBufferSize
      gpuDevice = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: maxBinding,
          maxBufferSize: maxBuf
        }
      })
      ort.env.webgpu.device = gpuDevice
      sapiensSession = await ort.InferenceSession.create(modelBuffer, {
        ...sessionOpts,
        executionProviders: [{ name: 'webgpu', storageBufferCacheMode: 'lazyRelease' } as ort.InferenceSession.ExecutionProviderConfig]
      })
      activeModel = variant
      activeDevice = 'webgpu'
      post({ type: 'loaded', id, device: activeDevice, dim: 768 })
      return
    } catch {
      gpuDevice?.destroy()
      /* fall through to multithreaded WASM */
    }
  }

  sapiensSession = await ort.InferenceSession.create(modelBuffer, {
    ...sessionOpts,
    executionProviders: ['wasm']
  })
  activeModel = variant
  activeDevice = 'wasm'
  post({ type: 'loaded', id, device: activeDevice, dim: 768 })
}

async function loadGemma2(id: number, cfg: EmbeddingGemmaConfig, remoteHost: string): Promise<void> {
  env.remoteHost = remoteHost

  if (cfg.backend !== 'webnn') {
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null)
    if (!adapter) {
      throw new Error('EmbeddingGemma 2 needs WebGPU (or WebNN on mobile). Switch to Sapiens2 or Remote API in Settings.')
    }
  }

  const progress_callback = (e: { status?: string; file?: string; loaded?: number; total?: number }) => {
    if (e.status !== 'progress') return
    post({ type: 'progress', id, file: e.file ?? '', loaded: e.loaded ?? 0, total: e.total ?? 0 })
  }

  const proc = (await AutoProcessor.from_pretrained(cfg.repo, { progress_callback })) as unknown as GemmaProcessor & {
    image_processor: { max_soft_tokens: number }
    video_processor?: { frame_processor?: { max_soft_tokens: number } }
  }

  proc.image_processor.max_soft_tokens = cfg.imageTokens
  const frameProc = proc.video_processor?.frame_processor
  if (frameProc) {
    frameProc.max_soft_tokens =
      cfg.backend === 'webnn' ? cfg.imageTokens : Math.min(frameProc.max_soft_tokens, cfg.imageTokens)
  }
  gemmaProcessor = proc

  if (cfg.backend === 'webnn') {
    const seqOpts = cfg.fixedSeqLen ? { padding: 'max_length', max_length: cfg.fixedSeqLen, truncation: true } : {}
    const probe = (await proc(
      null,
      [[new RawImage(new Uint8ClampedArray(64 * 48 * 4), 64, 48, 4)]],
      null,
      null,
      seqOpts
    )) as { pixel_values: { dims: number[] } }
    const { loadWebnnModel } = await import('./vlmWebnn')
    const loaded = await loadWebnnModel(cfg, remoteHost, probe.pixel_values.dims[1], (file, loadedBytes, total) =>
      post({ type: 'progress', id, file, loaded: loadedBytes, total })
    )
    gemmaModel = loaded.model
    activeDevice = `webnn-${loaded.device}`
  } else {
    const config = await AutoConfig.from_pretrained(cfg.repo, { progress_callback })
    ;(config as unknown as { audio_config: unknown }).audio_config = null
    gemmaModel = (await AutoModel.from_pretrained(cfg.repo, {
      config,
      dtype: cfg.dtype,
      progress_callback,
      device: 'webgpu',
      session_options: {
        executionProviders: [{ name: 'webgpu', storageBufferCacheMode: 'lazyRelease' }]
      }
    })) as unknown as GemmaModel
    activeDevice = 'webgpu'
  }

  gemmaCfg = cfg
  activeModel = 'embeddinggemma2'
  // Skip text warm-up pass (saves load time and mobile GPU memory — visual clustering first).
  post({ type: 'loaded', id, device: activeDevice, dim: cfg.visionDim })
}

async function embedFrames(id: number, frames: ImageBitmap[]): Promise<void> {
  try {
    if (frames.length === 0) throw new Error('No frames provided')

    if (activeModel === 'embeddinggemma2') {
      if (!gemmaModel || !gemmaProcessor || !gemmaCfg) throw new Error('EmbeddingGemma 2 not loaded')
      const raws = frames.map(bitmapToRaw)
      for (const b of frames) b.close()
      const opts = gemmaCfg.fixedSeqLen
        ? { padding: 'max_length', max_length: gemmaCfg.fixedSeqLen, truncation: true }
        : {}
      const inputs =
        raws.length === 1
          ? await gemmaProcessor(null, [raws], null, null, opts)
          : await gemmaProcessor(null, null, null, [new RawVideo(raws, raws.length)], opts)
      const out = await gemmaModel(inputs)
      const vec = Float32Array.from(out.sentence_embedding.data)
      if (vec.some((x) => !Number.isFinite(x))) throw new Error('Model returned NaN/non-finite embedding')
      post({ type: 'embedded', id, vector: vec }, [vec.buffer])
      return
    }

    if (activeModel === 'sapiens2-fp16' || activeModel === 'sapiens2-int8') {
      if (!sapiensSession) throw new Error('Sapiens2 not loaded')
      // For multi-frame videos on Sapiens2, average and L2-normalize frame vectors.
      let acc: Float32Array | null = null
      for (const bmp of frames) {
        const tensor = bitmapToSapiensTensor(bmp)
        bmp.close()
        const out = await sapiensSession.run({ pixel_values: tensor })
        const raw = out.embedding.data as Float32Array
        const norm = l2normalize(raw)
        if (!acc) acc = norm
        else for (let d = 0; d < acc.length; d++) acc[d] += norm[d]
      }
      const vec = frames.length > 1 && acc ? l2normalize(acc) : acc!
      if (vec.some((x) => !Number.isFinite(x))) throw new Error('Model returned NaN/non-finite embedding')
      post({ type: 'embedded', id, vector: vec }, [vec.buffer])
      return
    }

    throw new Error('No model loaded in worker')
  } finally {
    // Guarantee transferred bitmaps are always closed even on exception.
    for (const b of frames) {
      try {
        b.close()
      } catch {
        /* already closed */
      }
    }
  }
}

async function dispose(): Promise<void> {
  try {
    await gemmaModel?.dispose?.()
  } catch {
    /* ignore */
  }
  try {
    await sapiensSession?.release?.()
  } catch {
    /* ignore */
  }
  gemmaModel = null
  gemmaProcessor = null
  gemmaCfg = null
  sapiensSession = null
  sapiensTensorBuf = null
  activeModel = null
}

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const req = event.data
  void (async () => {
    try {
      if (req.type === 'load') {
        await dispose()
        if (req.model === 'embeddinggemma2') {
          if (!req.gemma) throw new Error('Missing EmbeddingGemma 2 config')
          await loadGemma2(req.id, req.gemma, req.remoteHost)
        } else {
          await loadSapiens2(req.id, req.model, req.remoteHost)
        }
      } else if (req.type === 'embed') {
        await embedFrames(req.id, req.frames)
      } else if (req.type === 'dispose') {
        await dispose()
      }
    } catch (err) {
      if (req.type === 'embed') {
        for (const b of req.frames) {
          try {
            b.close()
          } catch {
            /* ignore */
          }
        }
      }
      post({ type: 'error', id: req.id, ...toError(err) })
    }
  })()
})
