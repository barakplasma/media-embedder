/**
 * OpenAI-compatible remote inference client.
 * - True 4x concurrent batching with native limiter
 * - Longest-edge bounded JPEG encoding via OffscreenCanvas
 * - Strict secret redaction on every error
 * - Per-host upload consent & automatic API key clearing on origin change
 */

import { createLimiter, decodeBoundedBitmap, l2normalize } from './media'

export interface OpenAICompatConfig {
  baseUrl: string
  apiKey: string
  model: string
  concurrency?: number
  timeoutMs?: number
  maxRetries?: number
  batchSize?: number
}

const DEFAULT_CONCURRENCY = 4
const DEFAULT_TIMEOUT_MS = 60_000
const DEFAULT_MAX_RETRIES = 3
const DEFAULT_IMAGE_BATCH = 8
const MAX_RETRY_AFTER_MS = 20_000
const BASE_BACKOFF_MS = 500
const MAX_BACKOFF_MS = 8_000
const RATE_LIMIT_RETRIES = 6
const MAX_RATE_LIMIT_WAIT_MS = 65_000
const UPSTREAM_KEY_REJECTED = /api[_ -]?key not valid|invalid[_ -]?api[_ -]?key|API_KEY_INVALID|api key expired/i

let rateLimitedUntil = 0

function isLocalHostname(host: string): boolean {
  const h = host.toLowerCase().replace(/^\[|\]$/g, '')
  if (h === 'localhost' || h.endsWith('.localhost') || h.endsWith('.local')) return true
  if (h === '::1' || h === '0.0.0.0') return true
  return /^127\.|^10\.|^192\.168\.|^172\.(1[6-9]|2\d|3[01])\./.test(h)
}

export function normalizeBaseUrl(input: string | undefined | null): string {
  const raw = (input ?? '').trim()
  if (!raw) return ''
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(raw)
  let candidate = raw
  if (!hasScheme) {
    const hostname = raw.split(/[/?#]/)[0].replace(/:\d+$/, '')
    candidate = `${isLocalHostname(hostname) ? 'http' : 'https'}://${raw}`
  }
  let url: URL
  try {
    url = new URL(candidate)
  } catch {
    return ''
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return ''
  if (!url.hostname) return ''

  let path = url.pathname.replace(/\/+$/, '')
  path = path.replace(/\/(embeddings|chat\/completions|completions|models)$/, '')
  if (path === '') path = '/v1'
  return `${url.protocol}//${url.host}${path}`
}

/** Returns true only when both URLs parse cleanly and share the exact same origin. */
export function sameOrigin(a: string, b: string): boolean {
  try {
    return new URL(normalizeBaseUrl(a)).origin === new URL(normalizeBaseUrl(b)).origin
  } catch {
    return false
  }
}

export function openaiHost(baseUrl: string): string {
  try {
    return new URL(baseUrl).host
  } catch {
    return ''
  }
}

function mixedContentHint(url: string): string {
  if (globalThis.location?.protocol !== 'https:') return ''
  try {
    const u = new URL(url)
    if (u.protocol !== 'http:') return ''
    const h = u.hostname.replace(/^\[|\]$/g, '')
    if (h === 'localhost' || h.endsWith('.localhost') || h === '::1' || /^127\./.test(h)) return ''
    return `HTTPS page cannot call plain HTTP (${u.host}). Use an HTTPS URL or localhost.`
  } catch {
    return ''
  }
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function redactSecrets(input: string, key?: string): string {
  let out = input ?? ''
  if (key && key.length >= 8) {
    out = out.replace(new RegExp(escapeRegExp(key), 'g'), '***')
  }
  out = out.replace(/\bsk-[A-Za-z0-9._~+/-]{8,}/g, 'sk-***')
  out = out.replace(/\bBearer\s+[A-Za-z0-9._~+/-]+=*/gi, 'Bearer ***')
  out = out.replace(/([?&](?:api[-_]?key|access[-_]?token|token|key)=)[^&\s]+/gi, '$1***')
  return out
}

export type OpenAIErrorKind =
  | 'network'
  | 'timeout'
  | 'aborted'
  | 'auth'
  | 'rate-limit'
  | 'server'
  | 'bad-request'
  | 'not-found'
  | 'payload-too-large'
  | 'parse'

export class OpenAICompatError extends Error {
  readonly kind: OpenAIErrorKind
  readonly status?: number
  readonly retryable: boolean
  readonly hint: string
  readonly host: string

  constructor(
    kind: OpenAIErrorKind,
    message: string,
    opts: { status?: number; retryable?: boolean; hint?: string; host?: string; key?: string } = {}
  ) {
    super(redactSecrets(message, opts.key))
    this.name = 'OpenAICompatError'
    this.kind = kind
    this.status = opts.status
    this.retryable = opts.retryable ?? false
    this.hint = redactSecrets(opts.hint ?? '', opts.key)
    this.host = opts.host ?? ''
  }
}

export function describeOpenAIError(err: unknown): string {
  if (err instanceof OpenAICompatError) {
    const where = err.host ? ` (${err.host})` : ''
    return err.hint ? `${err.message}${where} — ${err.hint}` : `${err.message}${where}`
  }
  if (err instanceof Error) return redactSecrets(err.message)
  return 'Unknown remote API error'
}

function classifyStatus(status: number): { kind: OpenAIErrorKind; retryable: boolean; hint: string } {
  if (status === 401 || status === 403) return { kind: 'auth', retryable: false, hint: 'Check API key.' }
  if (status === 404) return { kind: 'not-found', retryable: false, hint: 'Check base URL and model ID.' }
  if (status === 413) return { kind: 'payload-too-large', retryable: false, hint: 'Lower max image width.' }
  if (status === 429) return { kind: 'rate-limit', retryable: true, hint: 'Rate limited by provider.' }
  if (status === 408) return { kind: 'timeout', retryable: true, hint: 'Endpoint timed out.' }
  if (status >= 500) return { kind: 'server', retryable: true, hint: 'Endpoint server error.' }
  return { kind: 'bad-request', retryable: false, hint: 'Model may not accept image inputs.' }
}

function sleep(ms: number, signal: AbortSignal | undefined, host: string): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new OpenAICompatError('aborted', 'Request cancelled', { host }))
      return
    }
    const onAbort = () => {
      clearTimeout(timer)
      reject(new OpenAICompatError('aborted', 'Request cancelled', { host }))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

function parseRetryAfter(value: string | null): number | null {
  if (!value) return null
  const trimmed = value.trim()
  if (/^\d+$/.test(trimmed)) return Math.min(Number(trimmed) * 1000, MAX_RETRY_AFTER_MS)
  const when = Date.parse(trimmed)
  return Number.isNaN(when) ? null : Math.min(Math.max(when - Date.now(), 0), MAX_RETRY_AFTER_MS)
}

function combineSignals(a: AbortSignal | undefined, b: AbortSignal): AbortSignal {
  if (!a) return b
  if (typeof AbortSignal.any === 'function') return AbortSignal.any([a, b])
  const ctrl = new AbortController()
  const onAbort = () => ctrl.abort()
  if (a.aborted || b.aborted) ctrl.abort()
  else {
    a.addEventListener('abort', onAbort, { once: true })
    b.addEventListener('abort', onAbort, { once: true })
  }
  return ctrl.signal
}

async function requestJSON<T>(
  cfg: OpenAICompatConfig,
  path: string,
  body: unknown,
  signal?: AbortSignal,
  method: 'GET' | 'POST' = 'POST'
): Promise<T> {
  const host = openaiHost(cfg.baseUrl)
  const url = `${cfg.baseUrl}${path}`
  const maxRetries = cfg.maxRetries ?? DEFAULT_MAX_RETRIES
  const timeoutMs = cfg.timeoutMs ?? DEFAULT_TIMEOUT_MS

  const mixed = mixedContentHint(url)
  if (mixed) throw new OpenAICompatError('network', `Blocked HTTP request to ${host}`, { hint: mixed, host })

  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`

  let lastError: OpenAICompatError | null = null

  for (let attempt = 0; attempt <= maxRetries + (lastError?.status === 429 ? RATE_LIMIT_RETRIES : 0); attempt++) {
    if (signal?.aborted) throw new OpenAICompatError('aborted', 'Request cancelled', { host })
    const cooldown = rateLimitedUntil - Date.now()
    if (cooldown > 0) await sleep(cooldown, signal, host)

    const timeoutCtrl = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      timeoutCtrl.abort()
    }, timeoutMs)

    let res: Response
    try {
      res = await fetch(url, {
        method,
        headers,
        ...(method === 'POST' ? { body: JSON.stringify(body) } : {}),
        signal: combineSignals(signal, timeoutCtrl.signal)
      })
    } catch (err) {
      clearTimeout(timer)
      if (signal?.aborted) throw new OpenAICompatError('aborted', 'Request cancelled', { host })
      lastError = timedOut
        ? new OpenAICompatError('timeout', `Request to ${host} timed out`, { retryable: true, host, key: cfg.apiKey })
        : new OpenAICompatError('network', `Could not reach ${host}: ${(err as Error)?.message ?? 'network error'}`, {
            retryable: true,
            hint: 'Check CORS headers, TLS certificate, and URL.',
            host,
            key: cfg.apiKey
          })
      if (attempt < maxRetries) {
        await sleep(Math.random() * Math.min(BASE_BACKOFF_MS * 2 ** attempt, MAX_BACKOFF_MS), signal, host)
        continue
      }
      throw lastError
    }
    clearTimeout(timer)

    if (!res.ok) {
      let { kind, retryable, hint } = classifyStatus(res.status)
      const detail = await res.text().catch(() => '')
      if (UPSTREAM_KEY_REJECTED.test(detail)) {
        kind = 'auth'
        retryable = false
        hint = 'Upstream provider rejected its API key.'
      }
      const err = new OpenAICompatError(
        kind,
        `${host} returned ${res.status}${detail ? `: ${detail.slice(0, 240)}` : ''}`,
        { status: res.status, retryable, hint, host, key: cfg.apiKey }
      )
      const limit = maxRetries + (res.status === 429 ? RATE_LIMIT_RETRIES : 0)
      if (!retryable || attempt >= limit) throw err
      lastError = err
      const after = parseRetryAfter(res.headers.get('Retry-After'))
      if (res.status === 429) {
        const ceiling = Math.min(5_000 * 2 ** attempt, MAX_RATE_LIMIT_WAIT_MS)
        const wait = Math.max(after ?? 0, ceiling / 2 + (Math.random() * ceiling) / 2)
        rateLimitedUntil = Math.max(rateLimitedUntil, Date.now() + wait)
        continue
      }
      await sleep(after ?? Math.random() * Math.min(BASE_BACKOFF_MS * 2 ** attempt, MAX_BACKOFF_MS), signal, host)
      continue
    }

    try {
      return (await res.json()) as T
    } catch {
      throw new OpenAICompatError('parse', `${host} returned non-JSON`, { status: res.status, host, key: cfg.apiKey })
    }
  }

  throw lastError ?? new OpenAICompatError('network', `Request to ${host} failed`, { host })
}

interface EmbeddingsResponse {
  data?: Array<{ embedding?: number[]; index?: number }>
  embedding?: number[]
}

function parseEmbeddings(json: EmbeddingsResponse, expected: number, host: string): Float32Array[] {
  if (!json?.data && Array.isArray(json?.embedding)) {
    return [l2normalize(json.embedding)]
  }
  const rows = json?.data
  if (!Array.isArray(rows)) {
    throw new OpenAICompatError('parse', 'Response had no `data` array', { host })
  }
  const ordered = rows.every((r) => typeof r?.index === 'number')
    ? [...rows].sort((a, b) => (a.index as number) - (b.index as number))
    : rows
  const out = ordered.map((r) => {
    if (!Array.isArray(r?.embedding)) {
      throw new OpenAICompatError('parse', 'Missing numeric embedding entry', { host })
    }
    return l2normalize(r.embedding)
  })
  if (out.length !== expected) {
    throw new OpenAICompatError('parse', `Expected ${expected} embeddings, got ${out.length}`, { host })
  }
  return out
}

/** Downscale image to JPEG data URI with longest edge bounded by `maxEdge`. */
export async function imageToDataURL(
  source: Blob | ImageBitmap,
  maxEdge = 384,
  quality = 0.8
): Promise<string> {
  let bitmap: ImageBitmap
  let owned = false

  if (typeof Blob !== 'undefined' && source instanceof Blob) {
    bitmap = await decodeBoundedBitmap(source, maxEdge, 'high')
    owned = true
  } else {
    bitmap = source as ImageBitmap
  }

  try {
    const scale = Math.min(1, maxEdge / Math.max(bitmap.width, bitmap.height))
    const width = Math.max(1, Math.round(bitmap.width * scale))
    const height = Math.max(1, Math.round(bitmap.height * scale))
    const canvas = new OffscreenCanvas(width, height)
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Could not create OffscreenCanvas 2D context')
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, width, height)
    ctx.drawImage(bitmap, 0, 0, width, height)

    const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality })
    const buf = new Uint8Array(await blob.arrayBuffer())
    let binary = ''
    for (let i = 0; i < buf.length; i++) binary += String.fromCharCode(buf[i])
    return `data:image/jpeg;base64,${btoa(binary)}`
  } finally {
    if (owned) bitmap.close()
  }
}

const UNSUPPORTED_CONTENT_PART = /Unsupported embedding content part type/
/** Base URLs that only accept omlx-style `items: [{ image }]` image batches. */
const itemsFormatHosts = new Set<string>()

export async function embedImages(
  cfg: OpenAICompatConfig,
  dataUrls: string[],
  signal?: AbortSignal,
  /** Fires per successful request, so callers keep those vectors even if a sibling request fails. */
  onBatch?: (start: number, vectors: Float32Array[]) => void
): Promise<Float32Array[]> {
  if (dataUrls.length === 0) return []
  const size = cfg.batchSize ?? DEFAULT_IMAGE_BATCH
  const batches: string[][] = []
  for (let i = 0; i < dataUrls.length; i += size) batches.push(dataUrls.slice(i, i + size))

  const limit = createLimiter(cfg.concurrency ?? DEFAULT_CONCURRENCY)
  const host = openaiHost(cfg.baseUrl)
  const settled = await Promise.allSettled(
    batches.map((batch, n) =>
      limit(async () => {
        const done = (json: EmbeddingsResponse) => {
          const vectors = parseEmbeddings(json, batch.length, host)
          onBatch?.(n * size, vectors)
          return vectors
        }
        const itemsBody = { model: cfg.model, items: batch.map((image) => ({ image })) }
        if (itemsFormatHosts.has(cfg.baseUrl)) {
          return done(await requestJSON<EmbeddingsResponse>(cfg, '/embeddings', itemsBody, signal))
        }
        let json: EmbeddingsResponse
        try {
          json = await requestJSON<EmbeddingsResponse>(
            cfg,
            '/embeddings',
            {
              model: cfg.model,
              input: batch.map((url) => ({ content: [{ type: 'image_url', image_url: { url } }] }))
            },
            signal
          )
        } catch (err) {
          // omlx reads a list in `input` as the parts of ONE embedding and rejects the wrapper; it batches via `items`.
          if (!(err instanceof OpenAICompatError) || !UNSUPPORTED_CONTENT_PART.test(err.message)) throw err
          itemsFormatHosts.add(cfg.baseUrl)
          json = await requestJSON<EmbeddingsResponse>(cfg, '/embeddings', itemsBody, signal)
        }
        return done(json)
      })
    )
  )
  return settled.flatMap((r) => {
    if (r.status === 'rejected') throw r.reason
    return r.value
  })
}

export async function probeDimension(cfg: OpenAICompatConfig, signal?: AbortSignal): Promise<number> {
  const json = await requestJSON<EmbeddingsResponse>(
    cfg,
    '/embeddings',
    { model: cfg.model, input: ['dimension probe'] },
    signal
  )
  const [vec] = parseEmbeddings(json, 1, openaiHost(cfg.baseUrl))
  return vec.length
}

export function openaiCacheNamespace(cfg: OpenAICompatConfig): string {
  return `@openai:${openaiHost(cfg.baseUrl)}:${cfg.model}/`
}

// ── Key storage & per-host consent ───────────────────────────────────────────
const KEY_STORAGE = 'mc_openai_key'
const CONSENT_STORAGE = 'mc_openai_consent'

export function getOpenAIKey(): string {
  try {
    return sessionStorage.getItem(KEY_STORAGE) || localStorage.getItem(KEY_STORAGE) || ''
  } catch {
    return ''
  }
}

export function setOpenAIKey(key: string, remember: boolean): void {
  try {
    sessionStorage.removeItem(KEY_STORAGE)
    localStorage.removeItem(KEY_STORAGE)
    if (!key) return
    ;(remember ? localStorage : sessionStorage).setItem(KEY_STORAGE, key)
  } catch {
    /* ignore */
  }
}

export function isOpenAIKeyRemembered(): boolean {
  try {
    return !!localStorage.getItem(KEY_STORAGE)
  } catch {
    return false
  }
}

export function hasOpenAIConsent(baseUrl: string): boolean {
  const host = openaiHost(baseUrl)
  if (!host) return false
  try {
    const raw = localStorage.getItem(CONSENT_STORAGE)
    return raw ? (JSON.parse(raw) as string[]).includes(host) : false
  } catch {
    return false
  }
}

export function recordOpenAIConsent(baseUrl: string): void {
  const host = openaiHost(baseUrl)
  if (!host) return
  try {
    const raw = localStorage.getItem(CONSENT_STORAGE)
    const hosts = raw ? (JSON.parse(raw) as string[]) : []
    if (!hosts.includes(host)) hosts.push(host)
    localStorage.setItem(CONSENT_STORAGE, JSON.stringify(hosts))
  } catch {
    /* ignore */
  }
}
