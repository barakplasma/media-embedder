/**
 * Model descriptors, cache namespaces, and lightweight mobile/WebNN detection.
 * Three focused backends: EmbeddingGemma 2, Sapiens2 (fp16/int8), and Remote OpenAI-compatible API.
 */

import type { EmbeddingGemmaConfig, EmbedProfile, ModelId, OpenAISettings, WebnnDevice } from './types'
import { normalizeBaseUrl, openaiCacheNamespace } from './openaiCompat'

export const IS_MOBILE =
  typeof navigator !== 'undefined' && /Android|iPhone|iPad|iPod|CrOS/i.test(navigator.userAgent)

export const MODEL_LABELS: Record<ModelId, string> = {
  embeddinggemma2: 'EmbeddingGemma 2 (visual + scenes)',
  'sapiens2-fp16': 'Sapiens2 fp16 (human pose & outfits)',
  'sapiens2-int8': 'Sapiens2 int8 (lightweight human)',
  openai: 'Remote API (OpenAI-compatible)'
}

export const GEMMA_FRAME_PX = 512
export const THUMB_PX = 96

let detectedWebnnDevices: WebnnDevice[] = []
let webnnProbe: Promise<WebnnDevice[]> | null = null
let hasGpuAdapter = false

/** Detect WebGL PowerVR GPU (e.g. Pixel 10, where WebGPU is ~330s/photo vs WebNN ~3s/photo). */
export function isPowerVRRenderer(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const gl = document.createElement('canvas').getContext('webgl')
    const ext = gl?.getExtension('WEBGL_debug_renderer_info')
    return !!gl && !!ext && /PowerVR|Imagination/i.test(String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)))
  } catch {
    return false
  }
}

/** Probe WebNN once (most native device first: npu -> gpu -> cpu). */
export function detectWebnnDevices(): Promise<WebnnDevice[]> {
  return (webnnProbe ??= probeWebnnDevices())
}

async function probeWebnnDevices(): Promise<WebnnDevice[]> {
  const ml = (navigator as Navigator & { ml?: { createContext: (opts: { deviceType: WebnnDevice }) => Promise<unknown> } }).ml
  if (!ml?.createContext) return detectedWebnnDevices

  // Only prefer WebNN over WebGPU on mobile/PowerVR or when WebGPU is missing.
  const gpuAdapter = await navigator.gpu?.requestAdapter().catch(() => null)
  hasGpuAdapter = !!gpuAdapter
  const needsWebnn = !gpuAdapter || isPowerVRRenderer() || IS_MOBILE
  if (!needsWebnn) return detectedWebnnDevices

  const found: WebnnDevice[] = []
  for (const deviceType of ['npu', 'gpu', 'cpu'] as const) {
    try {
      await ml.createContext({ deviceType })
      found.push(deviceType)
    } catch {
      /* deviceType unsupported on this hardware */
    }
  }
  detectedWebnnDevices = found
  return detectedWebnnDevices
}

export function getDetectedWebnnDevices(): WebnnDevice[] {
  return detectedWebnnDevices
}

/** Resolve EmbeddingGemma 2 configuration for current profile + hardware. */
export function getGemmaConfig(profile: EmbedProfile): EmbeddingGemmaConfig {
  const light = profile === 'light' ? true : profile === 'full' ? false : IS_MOBILE
  const useWebnn = detectedWebnnDevices.length > 0 && (isPowerVRRenderer() || !hasGpuAdapter)

  if (useWebnn) {
    return {
      repo: 'onnx-community/embeddinggemma-2-ONNX',
      dtype: 'fp16',
      visionDim: 768,
      framesPerVideo: 4,
      cachePrefix: '@embeddinggemma2-fp16-webnn-t70-s296/',
      downloadMB: 880,
      imageTokens: 70,
      fixedSeqLen: 296,
      backend: 'webnn',
      webnnDevices: detectedWebnnDevices
    }
  }

  if (light) {
    return {
      repo: 'onnx-community/embeddinggemma-2-ONNX',
      dtype: 'q4',
      visionDim: 768,
      framesPerVideo: 4,
      cachePrefix: '@embeddinggemma2-q4-t70-s296/',
      downloadMB: 316,
      imageTokens: 70,
      fixedSeqLen: 296
    }
  }

  return {
    repo: 'onnx-community/embeddinggemma-2-ONNX',
    dtype: 'q4',
    visionDim: 768,
    framesPerVideo: 8,
    cachePrefix: '@embeddinggemma2-q4/',
    downloadMB: 316,
    imageTokens: 280
  }
}

/**
 * IndexedDB namespace for a given model.
 * Note: Sapiens2 uses `@sapiens2-lb-*` because preprocessing now preserves aspect ratio
 * via letterboxing instead of stretching, preventing mixed-space vectors.
 */
export function cachePrefixFor(model: ModelId, profile: EmbedProfile, openai: OpenAISettings): string {
  if (model === 'embeddinggemma2') return getGemmaConfig(profile).cachePrefix
  if (model === 'sapiens2-fp16') return '@sapiens2-lb-fp16/'
  if (model === 'sapiens2-int8') return '@sapiens2-lb-int8/'
  const baseUrl = normalizeBaseUrl(openai.baseUrl)
  if (!baseUrl || !openai.model) return '@openai/'
  return openaiCacheNamespace({ baseUrl, apiKey: '', model: openai.model })
}

/** Normalize a custom HuggingFace mirror/proxy host. */
export function normalizeModelHost(host: string): string {
  const trimmed = host.trim().replace(/\/+$/, '')
  if (!trimmed) return 'https://huggingface.co'
  return /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`
}
