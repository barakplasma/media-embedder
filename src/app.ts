/**
 * Media Clusterer — Lean Application Shell
 * Coordinates folder intake, pipelined embedding, 2D projection, interactive map,
 * native viewer, visual Find Similar, Settings, and Overnight batch runner.
 */

import './sentry'
import {
  formatDuration,
  formatEta,
  generateFolderGridLayout,
  getNextImageInDirection,
  kmeansAsync,
  searchByCosine,
  spreadPointsAsync
} from './compute'
import { cacheClear, cacheCount, cacheGetBatch, loadFolder, saveFolder } from './db'
import { disposeEmbedder, embedFilesPipelined, loadEmbedder, type PauseController } from './embedder'
import { MapCanvas } from './mapCanvas'
import { collectDirectoryFiles, collectInputFiles, makeCacheKey } from './media'
import {
  cachePrefixFor,
  detectWebnnDevices,
  getDetectedWebnnDevices,
  IS_MOBILE,
  isPowerVRRenderer,
  MODEL_LABELS
} from './models'
import {
  describeOpenAIError,
  getOpenAIKey,
  hasOpenAIConsent,
  isOpenAIKeyRemembered,
  normalizeBaseUrl,
  openaiHost,
  probeDimension,
  recordOpenAIConsent,
  sameOrigin,
  setOpenAIKey,
  type OpenAICompatConfig
} from './openaiCompat'
import { runOvernight } from './overnight'
import { projectInWorker } from './projection'
import type { ModelId, OvernightStats, PhotoFile, ProjectionMethod, Settings } from './types'
import { MediaViewer } from './viewer'

const SETTINGS_KEY = 'mc_settings'
const VALID_MODELS = new Set<ModelId>(['embeddinggemma2', 'sapiens2-fp16', 'sapiens2-int8', 'openai'])
const VALID_PROJECTIONS = new Set<ProjectionMethod>(['UMAP', 'TSNE', 'PCA'])

function defaultSettings(): Settings {
  return {
    model: 'embeddinggemma2',
    embedProfile: 'auto',
    projection: 'UMAP',
    density: 1.0,
    drawBudget: IS_MOBILE ? 150 : 400,
    loopVideos: true,
    viewerOnly: false,
    doNotTrack: false,
    customModelHost: '',
    openai: { baseUrl: '', model: '', maxImageWidth: 384 }
  }
}

function loadSettings(): Settings {
  const base = defaultSettings()
  try {
    const raw = localStorage.getItem(SETTINGS_KEY)
    if (!raw) return base
    const saved = JSON.parse(raw) as Partial<Settings> & { modelVariant?: string }
    const modelCandidate = saved.model ?? saved.modelVariant
    if (modelCandidate && VALID_MODELS.has(modelCandidate as ModelId)) {
      base.model = modelCandidate as ModelId
    }
    if (saved.embedProfile === 'auto' || saved.embedProfile === 'light' || saved.embedProfile === 'full') {
      base.embedProfile = saved.embedProfile
    }
    if (saved.projection && VALID_PROJECTIONS.has(saved.projection)) base.projection = saved.projection
    if (typeof saved.density === 'number') base.density = Math.min(2.5, Math.max(0.5, saved.density))
    if (typeof saved.drawBudget === 'number') base.drawBudget = Math.min(1000, Math.max(80, saved.drawBudget))
    if (typeof saved.loopVideos === 'boolean') base.loopVideos = saved.loopVideos
    if (typeof saved.viewerOnly === 'boolean') base.viewerOnly = saved.viewerOnly
    if (typeof saved.doNotTrack === 'boolean') base.doNotTrack = saved.doNotTrack
    if (typeof saved.customModelHost === 'string') base.customModelHost = saved.customModelHost
    if (saved.openai) {
      base.openai = {
        baseUrl: typeof saved.openai.baseUrl === 'string' ? saved.openai.baseUrl : '',
        model: typeof saved.openai.model === 'string' ? saved.openai.model : '',
        maxImageWidth:
          typeof saved.openai.maxImageWidth === 'number'
            ? Math.min(2048, Math.max(128, saved.openai.maxImageWidth))
            : 384
      }
    }
  } catch {
    /* ignore malformed settings */
  }
  return base
}

function saveSettings(s: Settings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(s))
  } catch {
    /* quota */
  }
}

// ── DOM References ───────────────────────────────────────────────────────────
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T

const canvasEl = $<HTMLCanvasElement>('canvas')
const openBtn = $<HTMLButtonElement>('open-btn')
const cancelBtn = $<HTMLButtonElement>('cancel-btn')
const overnightBtn = $<HTMLButtonElement>('overnight-btn')
const modelQuick = $<HTMLSelectElement>('model-quick')
const clearSimilarBtn = $<HTMLButtonElement>('clear-similar-btn')
const recenterBtn = $<HTMLButtonElement>('recenter-btn')
const settingsBtn = $<HTMLButtonElement>('settings-btn')
const deviceBadge = $<HTMLSpanElement>('device-badge')
const cacheBadge = $<HTMLSpanElement>('cache-badge')
const fileInput = $<HTMLInputElement>('file-input')

const emptyState = $<HTMLElement>('empty-state')
const emptyOpenBtn = $<HTMLButtonElement>('empty-open-btn')
const reopenBtn = $<HTMLButtonElement>('reopen-btn')
const emptyOvernightBtn = $<HTMLButtonElement>('empty-overnight-btn')

const statusBar = $<HTMLDivElement>('status-bar')
const statusEl = $<HTMLSpanElement>('status')
const progressCountEl = $<HTMLSpanElement>('progress-count')
const progressWrap = $<HTMLDivElement>('progress-wrap')
const progressBar = $<HTMLDivElement>('progress-bar')
const embedToggleBtn = $<HTMLButtonElement>('embed-toggle-btn')
const embedToggleIcon = $<HTMLSpanElement>('embed-toggle-icon')
const embedToggleLabel = $<HTMLSpanElement>('embed-toggle-label')
const toastEl = $<HTMLDivElement>('toast')

// Settings dialog
const settingsModal = $<HTMLDialogElement>('settings-modal')
const settingModel = $<HTMLSelectElement>('setting-model')
const settingProfile = $<HTMLSelectElement>('setting-profile')
const settingProjection = $<HTMLSelectElement>('setting-projection')
const settingDensity = $<HTMLInputElement>('setting-density')
const settingDensityVal = $<HTMLSpanElement>('setting-density-val')
const settingBudget = $<HTMLInputElement>('setting-budget')
const settingBudgetVal = $<HTMLSpanElement>('setting-budget-val')
const settingLoopVideos = $<HTMLInputElement>('setting-loop-videos')
const settingViewerOnly = $<HTMLInputElement>('setting-viewer-only')
const settingDnt = $<HTMLInputElement>('setting-dnt')
const settingModelHost = $<HTMLInputElement>('setting-model-host')
const settingOpenaiUrl = $<HTMLInputElement>('setting-openai-url')
const settingOpenaiKey = $<HTMLInputElement>('setting-openai-key')
const settingOpenaiRemember = $<HTMLInputElement>('setting-openai-remember')
const settingOpenaiModel = $<HTMLInputElement>('setting-openai-model')
const settingOpenaiWidth = $<HTMLInputElement>('setting-openai-width')
const openaiTestBtn = $<HTMLButtonElement>('openai-test-btn')
const openaiTestResult = $<HTMLSpanElement>('openai-test-result')
const settingsCacheCount = $<HTMLSpanElement>('settings-cache-count')
const clearCacheBtn = $<HTMLButtonElement>('clear-cache-btn')
const settingsCloseBtn = $<HTMLButtonElement>('settings-close')
const settingsSaveBtn = $<HTMLButtonElement>('settings-save')
const settingsVersion = $<HTMLSpanElement>('settings-version')

// Consent dialog
const consentModal = $<HTMLDialogElement>('openai-consent-modal')
const consentHost = $<HTMLElement>('consent-host')
const consentAcceptBtn = $<HTMLButtonElement>('consent-accept')
const consentCancelBtn = $<HTMLButtonElement>('consent-cancel')

// Overnight overlay
const overnightEl = $<HTMLElement>('overnight')
const overnightPickBtn = $<HTMLButtonElement>('overnight-pick-btn')
const overnightFolderInfo = $<HTMLSpanElement>('overnight-folder-info')
const overnightModelsBox = $<HTMLDivElement>('overnight-models')
const overnightPct = $<HTMLDivElement>('overnight-pct')
const overnightBar = $<HTMLDivElement>('overnight-bar')
const overnightSummary = $<HTMLDivElement>('overnight-summary')
const overnightList = $<HTMLDivElement>('overnight-list')
const overnightMeta = $<HTMLDivElement>('overnight-meta')
const overnightStartBtn = $<HTMLButtonElement>('overnight-start-btn')
const overnightStopBtn = $<HTMLButtonElement>('overnight-stop-btn')
const overnightOpenMapBtn = $<HTMLButtonElement>('overnight-open-map-btn')
const overnightCloseBtn = $<HTMLButtonElement>('overnight-close-btn')

// ── App State ────────────────────────────────────────────────────────────────
let settings = loadSettings()
const map = new MapCanvas(canvasEl)
const viewer = new MediaViewer()

let currentFiles: PhotoFile[] = []
let currentVectors: Float32Array[] = []
let currentProjected: number[][] | null = null
let currentClusters: Int32Array | null = null
let currentFailed = new Set<number>()
let activeAbort: AbortController | null = null
let activeRunState: 'idle' | 'loading' | 'embedding' | 'paused' | 'stopped' | 'done' = 'idle'
let activeDoneCount = 0
let activeTotalCount = 0
let activePaused = false
let pauseWaiters: (() => void)[] = []
let toastTimer: number | null = null
let filePickerTarget: 'map' | 'overnight' = 'map'

// Overnight state
let overnightFiles: PhotoFile[] = []
let overnightAbort: AbortController | null = null
let overnightLastCompletedModel: ModelId | null = null

const embedPause: PauseController = {
  isPaused: () => activePaused,
  waitWhilePaused: (signal?: AbortSignal) => {
    if (!activePaused || signal?.aborted) return Promise.resolve()
    return new Promise<void>((resolve) => {
      const done = () => {
        signal?.removeEventListener('abort', done)
        resolve()
      }
      pauseWaiters.push(done)
      signal?.addEventListener('abort', done, { once: true })
    })
  }
}

function setPaused(paused: boolean): void {
  activePaused = paused
  if (!paused) {
    const waiters = pauseWaiters.splice(0)
    for (const w of waiters) w()
  }
}

function syncEmbedControls(): void {
  embedToggleBtn.classList.remove('btn-primary', 'is-running', 'is-paused')
  progressBar.classList.remove('paused', 'done')

  if (activeRunState === 'embedding') {
    embedToggleBtn.hidden = false
    embedToggleBtn.disabled = false
    embedToggleBtn.classList.add('is-running')
    embedToggleIcon.textContent = '⏸'
    embedToggleLabel.textContent = 'Pause'
    embedToggleBtn.title = 'Pause embedding (Space)'
    cancelBtn.hidden = false
  } else if (activeRunState === 'paused') {
    embedToggleBtn.hidden = false
    embedToggleBtn.disabled = false
    embedToggleBtn.classList.add('is-paused')
    embedToggleIcon.textContent = '▶'
    embedToggleLabel.textContent = 'Resume'
    embedToggleBtn.title = 'Resume embedding (Space)'
    progressBar.classList.add('paused')
    cancelBtn.hidden = false
  } else if (activeRunState === 'loading') {
    embedToggleBtn.hidden = false
    embedToggleBtn.disabled = true
    embedToggleBtn.classList.add('is-running')
    embedToggleIcon.textContent = '⏳'
    embedToggleLabel.textContent = 'Loading'
    embedToggleBtn.title = 'Loading model'
    cancelBtn.hidden = false
  } else if (activeRunState === 'stopped' && currentFiles.length > 0 && !settings.viewerOnly) {
    embedToggleBtn.hidden = false
    embedToggleBtn.disabled = false
    embedToggleBtn.classList.add('btn-primary')
    embedToggleIcon.textContent = '▶'
    embedToggleLabel.textContent = 'Resume'
    embedToggleBtn.title = 'Continue embedding remaining files'
    progressBar.classList.add('paused')
    cancelBtn.hidden = true
  } else {
    embedToggleBtn.hidden = true
    cancelBtn.hidden = true
    if (activeRunState === 'done') progressBar.classList.add('done')
  }
}

// ── UI Helpers ───────────────────────────────────────────────────────────────
function showToast(msg: string, ms = 3200): void {
  toastEl.textContent = msg
  toastEl.classList.add('visible')
  if (toastTimer) window.clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => toastEl.classList.remove('visible'), ms)
}

function setStatus(
  text: string | null,
  opts?: { pct?: number; done?: number; total?: number }
): void {
  if (!text) {
    statusBar.hidden = true
    return
  }
  statusBar.hidden = false
  statusEl.textContent = text
  if (opts?.done !== undefined && opts?.total !== undefined) {
    activeDoneCount = opts.done
    activeTotalCount = opts.total
    progressCountEl.hidden = false
    progressCountEl.textContent = `${opts.done.toLocaleString()} / ${opts.total.toLocaleString()}`
  } else if (opts?.total === undefined && opts?.done === undefined) {
    progressCountEl.hidden = true
  }
  if (opts?.pct === undefined) {
    progressWrap.hidden = true
  } else {
    progressWrap.hidden = false
    progressBar.style.width = `${Math.max(0, Math.min(100, opts.pct))}%`
  }
}

async function refreshCacheBadge(): Promise<void> {
  try {
    const prefix = cachePrefixFor(settings.model, settings.embedProfile, settings.openai)
    const count = await cacheCount(prefix)
    cacheBadge.textContent = `${count.toLocaleString()} cached`
    settingsCacheCount.textContent = `${count.toLocaleString()} cached for ${MODEL_LABELS[settings.model]}`
  } catch {
    cacheBadge.textContent = 'cache n/a'
  }
}

async function updateHardwareBadge(): Promise<void> {
  await detectWebnnDevices()
  const webnn = getDetectedWebnnDevices()
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null)
  if (webnn.length > 0 && (isPowerVRRenderer() || !gpu)) {
    deviceBadge.textContent = `WebNN (${webnn[0].toUpperCase()})`
  } else if (gpu) {
    deviceBadge.textContent = 'WebGPU'
  } else {
    deviceBadge.textContent = 'WASM CPU'
  }
}

function getOpenAIConfig(): (OpenAICompatConfig & { maxImageWidth: number }) | null {
  const baseUrl = normalizeBaseUrl(settings.openai.baseUrl)
  const model = settings.openai.model.trim()
  if (!baseUrl || !model) return null
  return {
    baseUrl,
    apiKey: getOpenAIKey(),
    model,
    maxImageWidth: settings.openai.maxImageWidth
  }
}

function ensureRemoteConsent(baseUrl: string): Promise<boolean> {
  if (hasOpenAIConsent(baseUrl)) return Promise.resolve(true)
  return new Promise((resolve) => {
    consentHost.textContent = openaiHost(baseUrl) || baseUrl
    const cleanup = (ok: boolean) => {
      consentAcceptBtn.removeEventListener('click', onAccept)
      consentCancelBtn.removeEventListener('click', onCancel)
      consentModal.removeEventListener('cancel', onCancel)
      if (consentModal.open) consentModal.close()
      resolve(ok)
    }
    const onAccept = () => {
      recordOpenAIConsent(baseUrl)
      cleanup(true)
    }
    const onCancel = () => cleanup(false)
    consentAcceptBtn.addEventListener('click', onAccept)
    consentCancelBtn.addEventListener('click', onCancel)
    consentModal.addEventListener('cancel', onCancel)
    consentModal.showModal()
  })
}

// ── Folder Picking ───────────────────────────────────────────────────────────
async function pickFolder(target: 'map' | 'overnight'): Promise<void> {
  filePickerTarget = target
  pickSeq++
  if (typeof window.showDirectoryPicker === 'function') {
    try {
      const dir = await window.showDirectoryPicker({ mode: 'read' })
      void saveFolder(dir).catch(() => {})
      await handlePickedFiles(await scanFolder(dir), target)
      return
    } catch (err) {
      if ((err as DOMException)?.name === 'AbortError') {
        setStatus(null)
        return
      }
    }
  }
  fileInput.value = ''
  fileInput.click()
}

function scanFolder(dir: FileSystemDirectoryHandle): Promise<PhotoFile[]> {
  setStatus('Scanning folder…')
  return collectDirectoryFiles(dir, (n) => setStatus(`Scanning folder… ${n.toLocaleString()} files`))
}

/** Bumped by every manual pick, so a slower automatic reopen never replaces the user's choice. */
let pickSeq = 0

type FolderPermission = FileSystemDirectoryHandle & {
  queryPermission?: () => Promise<PermissionState>
  requestPermission?: () => Promise<PermissionState>
}

async function reopenFolder(dir: FileSystemDirectoryHandle): Promise<void> {
  const seq = ++pickSeq
  try {
    const files = await scanFolder(dir)
    if (seq !== pickSeq) return
    if (files.length === 0) return await handlePickedFiles(files, 'map')
    // Cache only: reopening must never start a model download or an upload by itself.
    await openFilesOnMap(files, undefined, true)
  } catch {
    setStatus(null)
    showToast(`Could not reopen “${dir.name}”. Pick the folder again.`)
  }
}

/** After a reload: reopen right away if access is still granted, else offer a one-click button. */
async function restoreLastFolder(): Promise<void> {
  const seq = pickSeq
  const dir = (await loadFolder()) as FolderPermission | undefined
  if (!dir?.queryPermission || seq !== pickSeq) return
  if ((await dir.queryPermission()) === 'granted') return reopenFolder(dir)
  reopenBtn.textContent = `Reopen “${dir.name}”`
  reopenBtn.hidden = false
  emptyOpenBtn.classList.remove('btn-primary')
  reopenBtn.onclick = async () => {
    if ((await dir.requestPermission?.()) === 'granted') await reopenFolder(dir)
  }
}

fileInput.addEventListener('change', async () => {
  if (!fileInput.files || fileInput.files.length === 0) return
  const files = collectInputFiles(fileInput.files)
  await handlePickedFiles(files, filePickerTarget)
})

async function handlePickedFiles(files: PhotoFile[], target: 'map' | 'overnight'): Promise<void> {
  if (files.length === 0) {
    setStatus(null)
    showToast('No supported images or videos found in that folder.')
    return
  }

  if (target === 'overnight') {
    overnightFiles = files
    overnightFolderInfo.textContent = `${files.length.toLocaleString()} media files ready`
    overnightStartBtn.disabled = false
    overnightOpenMapBtn.hidden = true
    setStatus(null)
    return
  }

  await openFilesOnMap(files)
}

// ── Main Embed & Project Pipeline ────────────────────────────────────────────
async function openFilesOnMap(files: PhotoFile[], forceModel?: ModelId, cachedOnly = false): Promise<void> {
  setPaused(false)
  activeAbort?.abort()
  const ctrl = new AbortController()
  activeAbort = ctrl
  activeRunState = 'idle'
  syncEmbedControls()

  currentFiles = files
  currentVectors = []
  currentProjected = null
  currentClusters = null
  currentFailed = new Set()
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()

  emptyState.hidden = true
  recenterBtn.hidden = false
  clearSimilarBtn.hidden = true
  map.setSimilarity(null, null)

  // Show deterministic folder grid immediately so user can browse while embedding runs
  const gridPoints = generateFolderGridLayout(files)
  map.setFiles(files, gridPoints)
  viewer.setData(files, gridPoints, false)

  if (settings.viewerOnly) {
    setStatus('Viewer-only mode', { done: files.length, total: files.length, pct: 100 })
    return
  }

  // The cache namespace depends on the backend, so wait for the hardware probe
  await detectWebnnDevices()
  if (ctrl.signal.aborted) return

  const model = forceModel ?? settings.model
  const prefix = cachePrefixFor(model, settings.embedProfile, settings.openai)
  const keys = files.map((f) => `${prefix}${makeCacheKey(f)}`)

  // Fast-path: if 100% of files are already cached in IndexedDB, skip model loading completely!
  setStatus('Checking cache…', { done: 0, total: files.length, pct: 0 })
  const cached = await cacheGetBatch(keys)
  const firstCached = cached.find((v): v is Float32Array => v !== null && v.length > 0)
  const cachedReady = cached.reduce((acc, v) => acc + (v !== null && firstCached && v.length === firstCached.length ? 1 : 0), 0)
  const allCached =
    firstCached !== undefined && cached.every((v) => v !== null && v.length === firstCached.length)

  if (allCached) {
    currentVectors = cached as Float32Array[]
    await projectAndRender(ctrl.signal, files.length, files.length)
    await refreshCacheBadge()
    return
  }

  // Partial cache: map what we already have first, so a dead or slow backend can't hide it.
  if (firstCached) {
    currentVectors = cached.map((v) => (v?.length === firstCached.length ? v : new Float32Array(firstCached.length)))
    currentFailed = new Set(cached.flatMap((v, i) => (v?.length === firstCached.length ? [] : [i])))
    await projectAndRender(ctrl.signal, cachedReady, files.length)
    if (ctrl.signal.aborted) return
  }

  if (cachedOnly) {
    activeRunState = 'stopped'
    syncEmbedControls()
    if (!firstCached) setStatus('Not embedded yet', { done: 0, total: files.length, pct: 0 })
    await refreshCacheBadge()
    return
  }

  // Otherwise load backend and run pipelined embedding
  let openaiCfg: (OpenAICompatConfig & { maxImageWidth: number }) | undefined
  if (model === 'openai') {
    const cfg = getOpenAIConfig()
    if (!cfg) {
      setStatus(null)
      showToast('Configure Remote API Base URL and Model in Settings first.')
      openSettings()
      return
    }
    const ok = await ensureRemoteConsent(cfg.baseUrl)
    if (!ok) {
      activeRunState = 'stopped'
      syncEmbedControls()
      setStatus('Remote upload cancelled', { done: cachedReady, total: files.length, pct: (cachedReady / files.length) * 100 })
      return
    }
    openaiCfg = cfg
  }

  activeRunState = 'loading'
  syncEmbedControls()
  try {
    setStatus(`Loading ${MODEL_LABELS[model]}…`, { done: cachedReady, total: files.length, pct: 2 })
    const { device } = await loadEmbedder(model, {
      profile: settings.embedProfile,
      remoteHost: settings.customModelHost,
      openai: openaiCfg,
      onProgress: (pct, file) => {
        if (!ctrl.signal.aborted) {
          setStatus(`Loading ${file} (${Math.round(pct)}%)…`, { done: cachedReady, total: files.length, pct })
        }
      }
    })
    deviceBadge.textContent = device === 'remote' ? 'Remote API' : device.toUpperCase()

    if (ctrl.signal.aborted) return

    activeRunState = activePaused ? 'paused' : 'embedding'
    syncEmbedControls()

    const res = await embedFilesPipelined(files, {
      model,
      profile: settings.embedProfile,
      openai: openaiCfg,
      signal: ctrl.signal,
      pause: embedPause,
      onProgress: ({ done, total, rate, etaSec }) => {
        const pct = total > 0 ? (done / total) * 100 : 100
        if (activePaused) {
          setStatus('Paused · saved to cache', { done, total, pct })
          return
        }
        const rateTxt = rate > 0 ? `${rate.toFixed(1)}/s` : 'warming up'
        const etaTxt = Number.isFinite(etaSec) ? ` · ${formatEta(etaSec)}` : ''
        setStatus(`Embedding · ${rateTxt}${etaTxt}`, { done, total, pct })
      },
      onErrorToast: (msg) => showToast(msg, 5000)
    })

    currentVectors = res.vectors
    currentFailed = res.failedIndices
    const saved = res.cachedCount + res.embeddedCount

    if (res.stopReason === 'aborted') {
      activeRunState = 'stopped'
      syncEmbedControls()
      setStatus('Stopped · progress saved to cache', {
        done: saved,
        total: files.length,
        pct: files.length > 0 ? (saved / files.length) * 100 : 0
      })
      await refreshCacheBadge()
      return
    }
    if (res.stopReason === 'gpu-lost') {
      showToast('GPU reset detected — progress saved to cache. Retry or switch to Light/Sapiens2.', 5000)
    } else if (res.stopReason === 'low-memory') {
      showToast('Paused due to low memory — progress saved. Use Overnight mode for very large folders.', 5000)
    }

    await projectAndRender(ctrl.signal, saved, files.length)
    await refreshCacheBadge()
  } catch (err) {
    if (!ctrl.signal.aborted) {
      activeRunState = 'stopped'
      syncEmbedControls()
      const msg = model === 'openai' ? describeOpenAIError(err) : (err as Error)?.message || String(err)
      setStatus(`Error: ${msg}`, {
        done: activeDoneCount,
        total: files.length,
        pct: files.length > 0 ? (activeDoneCount / files.length) * 100 : 0
      })
      showToast(msg, 5000)
    }
  } finally {
    setPaused(false)
    if (activeAbort === ctrl) activeAbort = null
    if (activeRunState === 'loading' || activeRunState === 'embedding' || activeRunState === 'paused') {
      activeRunState = 'idle'
      syncEmbedControls()
    }
  }
}

async function projectAndRender(signal: AbortSignal, okCount: number, total: number): Promise<void> {
  if (signal.aborted || currentVectors.length === 0) return

  if (currentVectors.length < 3) {
    const pts = generateFolderGridLayout(currentFiles)
    map.setLayout(pts, null, currentFailed, true)
    viewer.setData(currentFiles, pts, true)
    activeRunState = 'done'
    syncEmbedControls()
    setStatus('Ready', { done: okCount, total, pct: total > 0 ? (okCount / total) * 100 : 100 })
    return
  }

  setStatus(`Projecting (${settings.projection})…`, { done: okCount, total, pct: 99 })
  const neighbors = Math.max(5, Math.min(20, Math.floor(Math.sqrt(currentVectors.length))))
  const projected = await projectInWorker(currentVectors, settings.projection, neighbors)
  if (signal.aborted) return

  currentProjected = projected
  const [points, clusters] = await Promise.all([
    spreadPointsAsync(projected, settings.density),
    kmeansAsync(projected, Math.min(8, Math.max(2, Math.round(Math.sqrt(projected.length / 20)))))
  ])
  if (signal.aborted) return

  currentClusters = clusters
  map.setLayout(points, clusters, currentFailed, true)
  viewer.setData(currentFiles, points, true)
  activeRunState = okCount < total ? 'stopped' : 'done'
  syncEmbedControls()
  const failSuffix = currentFailed.size > 0 ? ` · ${currentFailed.size} failed` : ''
  setStatus(`Mapped (${settings.projection})${failSuffix}`, {
    done: okCount,
    total,
    pct: total > 0 ? (okCount / total) * 100 : 100
  })
}

async function reSpreadCurrentLayout(): Promise<void> {
  if (!currentProjected) return
  const points = await spreadPointsAsync(currentProjected, settings.density)
  map.setLayout(points, currentClusters, currentFailed, true)
  viewer.setData(currentFiles, points, currentVectors.length > 0)
}

// ── Visual Find Similar ──────────────────────────────────────────────────────
function findSimilarTo(index: number): void {
  const query = currentVectors[index]
  if (!query || query.length === 0) {
    showToast('No embedding vector available for this file.')
    return
  }
  const { indices } = searchByCosine(query, currentVectors)
  map.setSimilarity(indices, index)
  map.setSelected(index, true)
  clearSimilarBtn.hidden = false
  showToast(`Highlighting closest visual matches to ${currentFiles[index]?.name ?? 'item'}`)
}

function clearSimilarity(): void {
  map.setSimilarity(null, null)
  clearSimilarBtn.hidden = true
}

// ── Wire Map & Viewer ────────────────────────────────────────────────────────
map.setDrawBudget(settings.drawBudget)
viewer.setLoopVideos(settings.loopVideos)

map.onSelect = (idx) => viewer.open(idx)
viewer.onIndexChange = (idx) => map.setSelected(idx, true)
viewer.onFindSimilar = (idx) => findSimilarTo(idx)

// Global keyboard navigation when no dialog is open
window.addEventListener('keydown', (e) => {
  if (viewer.isOpen() || settingsModal.open || consentModal.open || !overnightEl.hidden) return
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return
  if (currentFiles.length === 0) return

  const pts = map.getPoints()
  const sel = map.getSelected()

  if (e.key === ' ' && (activeRunState === 'embedding' || activeRunState === 'paused')) {
    e.preventDefault()
    toggleEmbedPause()
    return
  }
  if (e.key === 'Escape') {
    if (!clearSimilarBtn.hidden) clearSimilarity()
    return
  }
  if (e.key === 'Enter' && sel !== null) {
    e.preventDefault()
    viewer.open(sel)
    return
  }
  const dir =
    e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A'
      ? 'left'
      : e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D'
        ? 'right'
        : e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W'
          ? 'up'
          : e.key === 'ArrowDown' || e.key === 's' || e.key === 'S'
            ? 'down'
            : null
  if (dir) {
    e.preventDefault()
    const next = sel === null ? 0 : getNextImageInDirection(sel, pts, dir)
    map.setSelected(next, true)
  }
})

// ── Toolbar & Play/Pause Actions ─────────────────────────────────────────────
function toggleEmbedPause(): void {
  if (activeRunState === 'embedding') {
    setPaused(true)
    activeRunState = 'paused'
    syncEmbedControls()
    const pct = activeTotalCount > 0 ? (activeDoneCount / activeTotalCount) * 100 : 0
    setStatus('Paused · saved to cache', { done: activeDoneCount, total: activeTotalCount, pct })
  } else if (activeRunState === 'paused') {
    setPaused(false)
    activeRunState = 'embedding'
    syncEmbedControls()
    const pct = activeTotalCount > 0 ? (activeDoneCount / activeTotalCount) * 100 : 0
    setStatus('Resuming…', { done: activeDoneCount, total: activeTotalCount, pct })
  } else if (activeRunState === 'stopped' && currentFiles.length > 0) {
    void openFilesOnMap(currentFiles)
  }
}

embedToggleBtn.addEventListener('click', toggleEmbedPause)
openBtn.addEventListener('click', () => void pickFolder('map'))
emptyOpenBtn.addEventListener('click', () => void pickFolder('map'))
recenterBtn.addEventListener('click', () => map.fitCamera())
clearSimilarBtn.addEventListener('click', clearSimilarity)

cancelBtn.addEventListener('click', () => {
  setPaused(false)
  activeAbort?.abort()
  showToast('Stopping…')
})

modelQuick.value = settings.model
modelQuick.addEventListener('change', () => {
  const next = modelQuick.value as ModelId
  if (next === settings.model) return
  settings.model = next
  saveSettings(settings)
  disposeEmbedder()
  void refreshCacheBadge()
  if (currentFiles.length > 0 && !settings.viewerOnly) {
    void openFilesOnMap(currentFiles)
  }
})

// ── Settings Dialog ──────────────────────────────────────────────────────────
function openSettings(): void {
  settingModel.value = settings.model
  settingProfile.value = settings.embedProfile
  settingProjection.value = settings.projection
  settingDensity.value = String(settings.density)
  settingDensityVal.textContent = `${settings.density.toFixed(1)}×`
  settingBudget.value = String(settings.drawBudget)
  settingBudgetVal.textContent = String(settings.drawBudget)
  settingLoopVideos.checked = settings.loopVideos
  settingViewerOnly.checked = settings.viewerOnly
  settingDnt.checked = settings.doNotTrack
  settingModelHost.value = settings.customModelHost
  settingOpenaiUrl.value = settings.openai.baseUrl
  settingOpenaiKey.value = getOpenAIKey()
  settingOpenaiRemember.checked = isOpenAIKeyRemembered()
  settingOpenaiModel.value = settings.openai.model
  settingOpenaiWidth.value = String(settings.openai.maxImageWidth)
  openaiTestResult.textContent = ''
  settingsVersion.textContent = `v${__APP_VERSION__} (${__GIT_COMMIT__})`
  void refreshCacheBadge()
  settingsModal.showModal()
}

settingsBtn.addEventListener('click', openSettings)
settingsCloseBtn.addEventListener('click', () => settingsModal.close())
settingsModal.addEventListener('click', (e) => {
  if (e.target === settingsModal) settingsModal.close()
})

settingDensity.addEventListener('input', () => {
  settingDensityVal.textContent = `${Number(settingDensity.value).toFixed(1)}×`
})
settingBudget.addEventListener('input', () => {
  settingBudgetVal.textContent = settingBudget.value
})

openaiTestBtn.addEventListener('click', async () => {
  const baseUrl = normalizeBaseUrl(settingOpenaiUrl.value)
  const model = settingOpenaiModel.value.trim()
  if (!baseUrl || !model) {
    openaiTestResult.textContent = 'Enter a Base URL and Model ID first.'
    return
  }
  openaiTestBtn.disabled = true
  openaiTestResult.textContent = 'Testing…'
  try {
    const dim = await probeDimension({ baseUrl, apiKey: settingOpenaiKey.value.trim(), model })
    openaiTestResult.textContent = `OK (${dim}-dim vectors)`
  } catch (err) {
    openaiTestResult.textContent = describeOpenAIError(err)
  } finally {
    openaiTestBtn.disabled = false
  }
})

clearCacheBtn.addEventListener('click', async () => {
  await cacheClear()
  await refreshCacheBadge()
  showToast('Cleared cached vectors from IndexedDB.')
})

settingsSaveBtn.addEventListener('click', async () => {
  const prev = structuredClone(settings)
  const nextUrl = settingOpenaiUrl.value.trim()
  const rawKey = settingOpenaiKey.value.trim()

  // Security rule: automatically wipe stored API key if endpoint origin changed and user didn't enter a new one
  const originChanged = Boolean(prev.openai.baseUrl && nextUrl && !sameOrigin(prev.openai.baseUrl, nextUrl))
  if (originChanged && rawKey === getOpenAIKey()) {
    setOpenAIKey('', false)
    showToast('Endpoint origin changed — cleared previous API key.')
  } else {
    setOpenAIKey(rawKey, settingOpenaiRemember.checked)
  }

  settings = {
    model: settingModel.value as ModelId,
    embedProfile: settingProfile.value as Settings['embedProfile'],
    projection: settingProjection.value as ProjectionMethod,
    density: Number(settingDensity.value),
    drawBudget: Number(settingBudget.value),
    loopVideos: settingLoopVideos.checked,
    viewerOnly: settingViewerOnly.checked,
    doNotTrack: settingDnt.checked,
    customModelHost: settingModelHost.value.trim(),
    openai: {
      baseUrl: nextUrl,
      model: settingOpenaiModel.value.trim(),
      maxImageWidth: Math.min(2048, Math.max(128, Number(settingOpenaiWidth.value) || 384))
    }
  }
  saveSettings(settings)

  modelQuick.value = settings.model
  map.setDrawBudget(settings.drawBudget)
  viewer.setLoopVideos(settings.loopVideos)
  settingsModal.close()
  await refreshCacheBadge()

  const modelChanged =
    prev.model !== settings.model ||
    prev.embedProfile !== settings.embedProfile ||
    prev.customModelHost !== settings.customModelHost ||
    prev.openai.baseUrl !== settings.openai.baseUrl ||
    prev.openai.model !== settings.openai.model

  if (modelChanged) disposeEmbedder()

  if (currentFiles.length > 0) {
    if (modelChanged || prev.viewerOnly !== settings.viewerOnly) {
      void openFilesOnMap(currentFiles)
    } else if (prev.projection !== settings.projection && currentVectors.length >= 3) {
      const ctrl = new AbortController()
      activeAbort = ctrl
      await projectAndRender(ctrl.signal, currentFiles.length - currentFailed.size, currentFiles.length)
      activeAbort = null
    } else if (prev.density !== settings.density && currentProjected) {
      await reSpreadCurrentLayout()
    }
  }
})

// ── Overnight Batch Overlay ──────────────────────────────────────────────────
function openOvernight(): void {
  overnightEl.hidden = false
  if (overnightFiles.length === 0 && currentFiles.length > 0) {
    overnightFiles = currentFiles
    overnightFolderInfo.textContent = `${overnightFiles.length.toLocaleString()} media files ready`
    overnightStartBtn.disabled = false
  }
}

overnightBtn.addEventListener('click', openOvernight)
emptyOvernightBtn.addEventListener('click', openOvernight)
overnightPickBtn.addEventListener('click', () => void pickFolder('overnight'))

overnightCloseBtn.addEventListener('click', () => {
  if (overnightAbort) {
    showToast('Stop the active overnight run before closing.')
    return
  }
  overnightEl.hidden = true
})

function renderOvernightStats(st: OvernightStats): void {
  overnightPct.textContent = `${Math.round(st.pct)}%`
  overnightBar.style.width = `${st.pct}%`
  const rateTxt = st.rate > 0 ? `${st.rate.toFixed(1)} files/s` : 'warming up'
  const etaTxt = Number.isFinite(st.etaSec) ? `ETA ${formatDuration(st.etaSec)}` : 'ETA —'
  overnightSummary.textContent = st.finished
    ? `Finished in ${formatDuration(st.elapsedSec)} · ${st.processed.toLocaleString()}/${st.work.toLocaleString()} processed`
    : `${st.processed.toLocaleString()}/${st.work.toLocaleString()} · ${rateTxt} · ${etaTxt} · elapsed ${formatDuration(st.elapsedSec)}`

  overnightList.innerHTML = ''
  for (const m of st.models) {
    const row = document.createElement('div')
    row.className = 'overnight-row'
    const left = document.createElement('div')
    const title = document.createElement('div')
    title.textContent = m.label
    const sub = document.createElement('small')
    sub.textContent =
      m.state === 'loading'
        ? `Loading (${Math.round(m.loadPct)}%)`
        : m.message || `${m.cachedAtStart + m.embedded}/${m.total} cached${m.failed ? ` · ${m.failed} failed` : ''}`
    left.append(title, sub)

    const right = document.createElement('span')
    right.textContent =
      m.state === 'running' && m.rate > 0 ? `${m.rate.toFixed(1)}/s` : m.state.toUpperCase()
    row.append(left, right)
    overnightList.append(row)
  }

  const heapTxt = st.heapMB !== null ? ` · Heap ${Math.round(st.heapMB)}/${Math.round(st.heapLimitMB ?? 0)} MB` : ''
  overnightMeta.textContent = `Worker recycles: ${st.recycles} · Restarts: ${st.restarts}${heapTxt}`
}

overnightStartBtn.addEventListener('click', async () => {
  if (overnightFiles.length === 0) return
  const checked = Array.from(overnightModelsBox.querySelectorAll<HTMLInputElement>('input:checked')).map(
    (el) => el.value as ModelId
  )
  if (checked.length === 0) {
    showToast('Select at least one model to run.')
    return
  }

  let openaiCfg: (OpenAICompatConfig & { maxImageWidth: number }) | undefined
  if (checked.includes('openai')) {
    const cfg = getOpenAIConfig()
    if (!cfg) {
      showToast('Configure Remote API Base URL and Model in Settings first.')
      return
    }
    const ok = await ensureRemoteConsent(cfg.baseUrl)
    if (!ok) return
    openaiCfg = cfg
  }

  setPaused(false)
  activeAbort?.abort()
  const ctrl = new AbortController()
  overnightAbort = ctrl
  overnightLastCompletedModel = null

  overnightStartBtn.hidden = true
  overnightStopBtn.hidden = false
  overnightOpenMapBtn.hidden = true
  overnightPickBtn.disabled = true

  const stats = await runOvernight({
    files: overnightFiles,
    models: checked,
    profile: settings.embedProfile,
    remoteHost: settings.customModelHost,
    openai: openaiCfg,
    signal: ctrl.signal,
    onUpdate: renderOvernightStats
  })

  overnightAbort = null
  overnightStartBtn.hidden = false
  overnightStopBtn.hidden = true
  overnightPickBtn.disabled = false

  const doneModel = stats.models.find((m) => m.state === 'done' || m.embedded > 0 || m.cachedAtStart > 0)
  if (doneModel) {
    overnightLastCompletedModel = doneModel.id
    overnightOpenMapBtn.hidden = false
  }
  await refreshCacheBadge()
})

overnightStopBtn.addEventListener('click', () => {
  overnightAbort?.abort()
  overnightStopBtn.disabled = true
  setTimeout(() => {
    overnightStopBtn.disabled = false
  }, 500)
})

overnightOpenMapBtn.addEventListener('click', () => {
  if (overnightFiles.length === 0) return
  const targetModel = overnightLastCompletedModel ?? settings.model
  settings.model = targetModel
  modelQuick.value = targetModel
  saveSettings(settings)
  overnightEl.hidden = true
  void openFilesOnMap(overnightFiles, targetModel)
})

// ── Boot ─────────────────────────────────────────────────────────────────────
void updateHardwareBadge()
void refreshCacheBadge()
void restoreLastFolder().catch(() => {})
