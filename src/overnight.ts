/**
 * Overnight unattended embedding runner — clean Web Worker recycling (no hidden iframes).
 *
 * Processes large folders across one or more models unattended, keeping the screen awake via
 * Screen Wake Lock, checkpointing directly into IndexedDB, and recycling the inference Web
 * Worker between chunks (500 files or low heap) to reclaim WASM linear memory and GPU buffers.
 */

import { cacheHasBatch } from './db'
import { disposeEmbedder, embedFilesPipelined, loadEmbedder } from './embedder'
import { getHeapMB, makeCacheKey } from './media'
import { cachePrefixFor, MODEL_LABELS } from './models'
import type { OpenAICompatConfig } from './openaiCompat'
import type { EmbedProfile, ModelId, OvernightModelStats, OvernightStats, PhotoFile } from './types'

export interface OvernightOptions {
  files: PhotoFile[]
  models: ModelId[]
  profile: EmbedProfile
  remoteHost: string
  openai?: OpenAICompatConfig & { maxImageWidth: number }
  chunkSize?: number
  signal: AbortSignal
  onUpdate: (stats: OvernightStats) => void
}

const RATE_WINDOW_MS = 3 * 60_000

function createRateTracker() {
  const samples: [number, number][] = []
  return {
    add(n: number) {
      const t = performance.now()
      samples.push([t, n])
      while (samples.length > 2 && samples[0][0] < t - RATE_WINDOW_MS) samples.shift()
    },
    reset() {
      samples.length = 0
    },
    get value(): number {
      if (samples.length < 2) return 0
      const [t0, n0] = samples[0]
      const [t1, n1] = samples[samples.length - 1]
      return t1 > t0 ? ((n1 - n0) * 1000) / (t1 - t0) : 0
    }
  }
}

async function acquireWakeLock(): Promise<WakeLockSentinel | null> {
  try {
    if ('wakeLock' in navigator) {
      return await navigator.wakeLock.request('screen')
    }
  } catch {
    /* wake lock optional */
  }
  return null
}

export async function runOvernight(opts: OvernightOptions): Promise<OvernightStats> {
  const chunkSize = opts.chunkSize ?? 500
  const { files, models: picked, profile, remoteHost, openai, signal, onUpdate } = opts

  // Keep screen awake while running (re-acquire on tab visibility return)
  let wakeLock = await acquireWakeLock()
  const onVis = () => {
    if (document.visibilityState === 'visible' && !signal.aborted) {
      void acquireWakeLock().then((wl) => {
        if (wl) wakeLock = wl
      })
    }
  }
  document.addEventListener('visibilitychange', onVis)

  // Compute exact uncached work per model in one key-only pass per model
  const pendingByModel: PhotoFile[][] = []
  const modelStats: OvernightModelStats[] = []

  for (const id of picked) {
    const prefix = cachePrefixFor(id, profile, {
      baseUrl: openai?.baseUrl ?? '',
      model: openai?.model ?? '',
      maxImageWidth: openai?.maxImageWidth ?? 384
    })
    const keys = files.map((f) => `${prefix}${makeCacheKey(f)}`)
    const have = await cacheHasBatch(keys)
    const pending = files.filter((_, i) => !have[i])
    pendingByModel.push(pending)
    modelStats.push({
      id,
      label: MODEL_LABELS[id],
      state: pending.length === 0 ? 'done' : 'waiting',
      total: files.length,
      cachedAtStart: files.length - pending.length,
      embedded: 0,
      failed: 0,
      remaining: pending.length,
      loadPct: 0,
      rate: 0,
      etaSec: NaN,
      message: ''
    })
  }

  const stats: OvernightStats = {
    models: modelStats,
    startedAt: Date.now(),
    elapsedSec: 0,
    work: pendingByModel.reduce((acc, p) => acc + p.length, 0),
    processed: 0,
    pct: 0,
    rate: 0,
    etaSec: NaN,
    recycles: 0,
    restarts: 0,
    heapMB: null,
    heapLimitMB: null,
    finished: false
  }

  const overallRate = createRateTracker()
  const modelRate = createRateTracker()
  let inFlightDone = 0

  const publish = () => {
    const settled = modelStats.reduce((a, m) => a + m.embedded + m.failed, 0)
    stats.processed = settled + inFlightDone
    stats.pct = stats.work > 0 ? Math.min(100, (100 * stats.processed) / stats.work) : 100
    stats.elapsedSec = (Date.now() - stats.startedAt) / 1000
    overallRate.add(stats.processed)
    stats.rate = overallRate.value
    stats.etaSec = stats.rate > 0 ? (stats.work - stats.processed) / stats.rate : NaN

    const h = getHeapMB()
    stats.heapMB = h?.used ?? null
    stats.heapLimitMB = h?.limit ?? null

    const active = modelStats.find((m) => m.state === 'loading' || m.state === 'running')
    if (active) {
      modelRate.add(active.embedded + active.failed + inFlightDone)
      active.rate = modelRate.value
      const left = Math.max(0, active.remaining - inFlightDone)
      active.etaSec = active.rate > 0 ? left / active.rate : NaN
    }
    onUpdate(stats)
  }

  const ticker = setInterval(publish, 1000)
  publish()

  try {
    for (let mi = 0; mi < picked.length; mi++) {
      const modelId = picked[mi]
      const st = modelStats[mi]
      let pending = pendingByModel[mi]
      modelRate.reset()

      if (pending.length === 0) {
        st.state = 'done'
        continue
      }

      let consecutiveFailures = 0

      while (pending.length > 0) {
        if (signal.aborted) {
          st.state = 'stopped'
          break
        }

        // Recycle the worker cleanly at the start of every chunk to cap WASM/GPU memory
        if (modelId !== 'openai') {
          disposeEmbedder()
          stats.recycles++
        }

        st.state = 'loading'
        st.loadPct = 0
        inFlightDone = 0
        publish()

        try {
          await loadEmbedder(modelId, {
            profile,
            remoteHost,
            openai,
            onProgress: (pct) => {
              st.loadPct = pct
            }
          })
        } catch (err) {
          consecutiveFailures++
          stats.restarts++
          st.message = `Load error: ${(err as Error).message}`
          if (consecutiveFailures >= 3) {
            st.state = 'failed'
            break
          }
          await new Promise((r) => setTimeout(r, 1500))
          continue
        }

        if (signal.aborted) {
          st.state = 'stopped'
          break
        }

        st.state = 'running'
        const chunk = pending.slice(0, chunkSize)
        const prefix = cachePrefixFor(modelId, profile, {
          baseUrl: openai?.baseUrl ?? '',
          model: openai?.model ?? '',
          maxImageWidth: openai?.maxImageWidth ?? 384
        })

        const res = await embedFilesPipelined(chunk, {
          model: modelId,
          profile,
          openai,
          signal,
          discardVectors: true,
          minFreeHeapRatio: 0.2,
          onProgress: (p) => {
            inFlightDone = p.done
          }
        })

        // Verify durable IndexedDB truth for this chunk
        const have = await cacheHasBatch(chunk.map((f) => `${prefix}${makeCacheKey(f)}`))
        const unwritten: PhotoFile[] = []
        let chunkEmbedded = 0
        for (let i = 0; i < chunk.length; i++) {
          if (have[i]) chunkEmbedded++
          else unwritten.push(chunk[i])
        }

        st.embedded += chunkEmbedded
        inFlightDone = 0
        pending = pending.slice(chunk.length)

        if (res.stopReason === 'aborted') {
          pending.unshift(...unwritten)
          st.state = 'stopped'
          break
        } else if (res.stopReason === 'ok') {
          // Clean chunk finish: any unwritten file was undecodable/failed on its own
          st.failed += unwritten.length
          consecutiveFailures = 0
        } else if (res.stopReason === 'low-memory') {
          // Intentional early recycle — put unwritten items back at the front
          pending.unshift(...unwritten)
          consecutiveFailures = 0
          st.message = 'Recycled worker due to low heap headroom'
        } else if (res.stopReason === 'gpu-lost') {
          stats.restarts++
          consecutiveFailures++
          st.message = 'GPU reset — recycling worker'
          pending.unshift(...unwritten)
          if (consecutiveFailures >= 3) {
            st.state = 'failed'
            st.message = 'Repeated GPU resets — try Light budget or Sapiens2'
            break
          }
          await new Promise((r) => setTimeout(r, 1500))
        }

        st.remaining = pending.length
        publish()
      }

      if (st.state !== 'stopped' && st.state !== 'failed') {
        st.state = 'done'
        st.remaining = 0
        st.etaSec = 0
      }

      if (signal.aborted) {
        for (const m of modelStats) if (m.state === 'waiting') m.state = 'stopped'
        break
      }
    }
  } finally {
    clearInterval(ticker)
    document.removeEventListener('visibilitychange', onVis)
    void wakeLock?.release().catch(() => {})
    disposeEmbedder()
    stats.finished = true
    publish()
  }

  return stats
}
