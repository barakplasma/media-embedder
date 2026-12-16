/**
 * Core type definitions for Media Clusterer
 */

export type Phase = 'idle' | 'loading' | 'embedding' | 'projecting' | 'ready'

export type ModelId = 'embeddinggemma2' | 'sapiens2-fp16' | 'sapiens2-int8' | 'openai'

export type ProjectionMethod = 'UMAP' | 'TSNE' | 'PCA'

export type EmbedProfile = 'auto' | 'light' | 'full'

export type WebnnDevice = 'npu' | 'gpu' | 'cpu'

export type InferenceDevice = 'webgpu' | 'wasm' | `webnn-${WebnnDevice}`

/** Lightweight photo/video entry — no eager objectURLs or EXIF bloat. */
export interface PhotoFile {
  name: string
  size: number
  lastModified: number
  file: File
  isVideo: boolean
}

export type Point = readonly [x: number, y: number]

export interface Camera {
  x: number
  y: number
  scale: number
}

export type CacheKey = string

export interface OpenAISettings {
  baseUrl: string
  model: string
  maxImageWidth: number
}

export interface Settings {
  model: ModelId
  embedProfile: EmbedProfile
  projection: ProjectionMethod
  density: number
  drawBudget: number
  loopVideos: boolean
  viewerOnly: boolean
  doNotTrack: boolean
  customModelHost: string
  openai: OpenAISettings
}

export interface EmbeddingGemmaConfig {
  repo: string
  dtype: 'q4' | 'fp16'
  visionDim: number
  framesPerVideo: number
  cachePrefix: string
  downloadMB: number
  imageTokens: number
  fixedSeqLen?: number
  backend?: 'webnn'
  webnnDevices?: WebnnDevice[]
}

/** Messages sent from main thread -> unified inference worker. */
export type WorkerRequest =
  | {
      type: 'load'
      id: number
      model: Exclude<ModelId, 'openai'>
      remoteHost: string
      gemma?: EmbeddingGemmaConfig
    }
  | { type: 'embed'; id: number; frames: ImageBitmap[] }
  | { type: 'dispose'; id: number }

/** Messages sent from unified inference worker -> main thread. */
export type WorkerResponse =
  | { type: 'progress'; id: number; file: string; loaded: number; total: number }
  | { type: 'loaded'; id: number; device: InferenceDevice; dim: number }
  | { type: 'embedded'; id: number; vector: Float32Array }
  | { type: 'error'; id: number; message: string; name: string }

/** Projection worker messages. */
export interface ProjectionRequest {
  id: number
  method: ProjectionMethod
  nNeighbors: number
  flat: Float32Array
  n: number
  dim: number
}

export type ProjectionResponse =
  | { type: 'projected'; id: number; points: Float64Array }
  | { type: 'error'; id: number; message: string; name: string }

export interface OvernightModelStats {
  id: ModelId
  label: string
  state: 'waiting' | 'loading' | 'running' | 'done' | 'failed' | 'stopped'
  total: number
  cachedAtStart: number
  embedded: number
  failed: number
  remaining: number
  loadPct: number
  rate: number
  etaSec: number
  message: string
}

export interface OvernightStats {
  models: OvernightModelStats[]
  startedAt: number
  elapsedSec: number
  work: number
  processed: number
  pct: number
  rate: number
  etaSec: number
  recycles: number
  restarts: number
  heapMB: number | null
  heapLimitMB: number | null
  finished: boolean
}

declare global {
  const __GIT_BRANCH__: string
  const __GIT_COMMIT__: string
  const __APP_VERSION__: string
  interface Window {
    showDirectoryPicker?: (options?: { mode?: 'read' | 'readwrite' }) => Promise<FileSystemDirectoryHandle>
  }
}
