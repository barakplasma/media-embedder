import { test, expect, type Page } from '@playwright/test'
import { startMockOpenAIServer, type MockOpenAIServer } from './mockOpenAI'

const ALL_FIXTURES = ['cats.jpg', 'tiger.png', 'football.webp', 'butterfly.jpg', 'cats.mp4', 'tiger.webm']
const IMAGE_FIXTURES = ['cats.jpg', 'tiger.png', 'football.webp', 'butterfly.jpg']

/**
 * Install an in-memory `showDirectoryPicker` backed by the real fixture files in `/e2e/fixtures/`.
 * Allows clicking the actual `#open-btn` / `#overnight-pick-btn` controls without test backdoors.
 */
async function installFixturePicker(
  page: Page,
  entries: Array<{ fixture: string; name: string; lastModified: number }>
): Promise<void> {
  await page.evaluate((items) => {
    const w = window as unknown as { showDirectoryPicker?: () => Promise<unknown> }
    w.showDirectoryPicker = async () => {
      const blobs = new Map<string, Blob>()
      for (const item of items) {
        if (!blobs.has(item.fixture)) {
          const res = await fetch(`/e2e/fixtures/${item.fixture}`)
          blobs.set(item.fixture, await res.blob())
        }
      }
      const handles = items.map((item) => {
        const blob = blobs.get(item.fixture)!
        const file = new File([blob], item.name, { type: blob.type, lastModified: item.lastModified })
        return [
          item.name,
          {
            kind: 'file',
            name: item.name,
            getFile: async () => file
          }
        ] as const
      })
      return {
        kind: 'directory',
        name: 'fixtures',
        async *[Symbol.asyncIterator]() {
          for (const h of handles) yield h
        }
      }
    }
  }, entries)
}

function makeFixtureEntries(names: string[], copies = 1) {
  const out: Array<{ fixture: string; name: string; lastModified: number }> = []
  let idx = 0
  for (let c = 0; c < copies; c++) {
    for (const f of names) {
      const dot = f.lastIndexOf('.')
      const name = copies === 1 ? f : `${f.slice(0, dot)}_${c}${f.slice(dot)}`
      out.push({ fixture: f, name, lastModified: 1_700_000_000_000 + idx * 1000 })
      idx++
    }
  }
  return out
}

async function countIndexedDBVectors(page: Page): Promise<number> {
  return page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open('photo-organizer-v1', 2)
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains('embeddings')) req.result.createObjectStore('embeddings')
      }
      req.onsuccess = () => resolve(req.result)
      req.onerror = () => reject(req.error)
    })
    return new Promise<number>((resolve, reject) => {
      const req = db.transaction('embeddings', 'readonly').objectStore('embeddings').count()
      req.onsuccess = () => resolve(req.result)
      req.onerror = () => reject(req.error)
    })
  })
}

async function configureRemoteInSettings(page: Page, baseUrl: string, model = 'mock-embed-v1', apiKey = ''): Promise<void> {
  await page.locator('#settings-btn').click()
  await expect(page.locator('#settings-modal')).toBeVisible()
  await page.locator('#setting-model').selectOption('openai')
  await page.locator('#setting-openai-url').fill(baseUrl)
  await page.locator('#setting-openai-model').fill(model)
  await page.locator('#setting-openai-key').fill(apiKey)
  await page.locator('#openai-test-btn').click()
  await expect(page.locator('#openai-test-result')).toContainText('OK (16-dim vectors)')
  await page.locator('#settings-save').click()
  await expect(page.locator('#settings-modal')).toBeHidden()
}

test.describe('Media Clusterer end-to-end flows', () => {
  let mockServer: MockOpenAIServer

  test.beforeAll(async () => {
    mockServer = await startMockOpenAIServer(16)
  })

  test.afterAll(async () => {
    await mockServer.close()
  })

  test.beforeEach(async ({ page }) => {
    mockServer.resetStats()
    mockServer.setDelay(0)
    // Hide WebGPU so default CPU tests behave identically across all machines
    await page.addInitScript(() => {
      if (navigator.gpu) navigator.gpu.requestAdapter = async () => null
    })
  })

  test('zero-state loads cleanly and viewer-only mode maps folder without network or model fetches', async ({ page }) => {
    const pageErrors: string[] = []
    const externalFetches: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))
    page.on('request', (req) => {
      if (/huggingface\.co|jsdelivr\.net|\.onnx/.test(req.url())) externalFetches.push(req.url())
    })

    await page.goto('/')
    await expect(page.locator('#empty-state')).toBeVisible()
    await expect(page.locator('#status-bar')).toBeHidden()

    // Enable Viewer-only mode via Settings
    await page.locator('#settings-btn').click()
    await page.locator('#setting-viewer-only').check()
    await page.locator('#settings-save').click()

    await installFixturePicker(page, makeFixtureEntries(ALL_FIXTURES))
    await page.locator('#empty-open-btn').click()

    await expect(page.locator('#empty-state')).toBeHidden()
    await expect(page.locator('#status-bar')).toBeVisible()
    await expect(page.locator('#progress-count')).toHaveText('6 / 6')
    await expect(page.locator('#status')).toContainText('Viewer-only mode')
    await expect(page.locator('#embed-toggle-btn')).toBeHidden()
    await expect(page.locator('#recenter-btn')).toBeVisible()

    expect(externalFetches).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('progress bar, #/# counter, and Pause/Resume work cleanly mid-embedding', async ({ page }, testInfo) => {
    await page.goto('/')
    await configureRemoteInSettings(page, mockServer.baseUrl)

    // 40 images -> Chunk 1 (32 images) + Chunk 2 (8 images), so pausing after Chunk 1 halts before Chunk 2
    const entries = makeFixtureEntries(IMAGE_FIXTURES, 10)
    await installFixturePicker(page, entries)

    const holdFirstChunk = mockServer.holdNextImageBatch()
    await page.locator('#open-btn').click()

    // Per-host upload consent dialog appears once before uploading
    await expect(page.locator('#openai-consent-modal')).toBeVisible()
    await expect(page.locator('#consent-host')).toHaveText(mockServer.host)
    await page.locator('#consent-accept').click()

    // Wait for first batch HTTP request to arrive at mock server
    await holdFirstChunk.arrived

    // While running: HUD visible, Pause button obvious, #/# shows 0 / 40
    await expect(page.locator('#status-bar')).toBeVisible()
    await expect(page.locator('#embed-toggle-btn')).toBeVisible()
    await expect(page.locator('#embed-toggle-label')).toHaveText('Pause')
    await expect(page.locator('#progress-count')).toHaveText('0 / 40')
    await expect(page.locator('#cancel-btn')).toBeVisible()

    // Click Pause while Chunk 1 is in-flight
    await page.locator('#embed-toggle-btn').click()
    await expect(page.locator('#embed-toggle-label')).toHaveText('Resume')
    await expect(page.locator('#progress-bar')).toHaveClass(/paused/)
    await expect(page.locator('#status')).toContainText('Paused')

    // Release Chunk 1 — its 32 items finish & flush to IndexedDB, then pipeline blocks before Chunk 2
    holdFirstChunk.release()
    await expect(page.locator('#progress-count')).toHaveText('32 / 40', { timeout: 15_000 })
    const barWidthPaused = await page.evaluate(() => document.getElementById('progress-bar')!.style.width)
    expect(barWidthPaused).toBe('80%')

    const requestsWhilePaused = mockServer.stats.imageRequests
    await page.waitForTimeout(350)
    expect(mockServer.stats.imageRequests, 'no new requests while paused').toBe(requestsWhilePaused)
    expect(await countIndexedDBVectors(page), 'paused progress flushed to IndexedDB').toBe(32)

    // Resume (Space key on desktop, button tap on mobile)
    if (testInfo.project.name === 'cpu-desktop') {
      await page.keyboard.press('Space')
    } else {
      await page.locator('#embed-toggle-btn').click()
    }

    await expect(page.locator('#progress-count')).toHaveText('40 / 40', { timeout: 15_000 })
    await expect(page.locator('#progress-bar')).toHaveClass(/done/)
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    await expect(page.locator('#embed-toggle-btn')).toBeHidden()
    expect(await countIndexedDBVectors(page)).toBe(40)
  })

  test('Stop preserves cached vectors, Resume finishes remainder, and cached reload skips inference', async ({ page }) => {
    await page.goto('/')
    await configureRemoteInSettings(page, mockServer.baseUrl)

    const entries = makeFixtureEntries(IMAGE_FIXTURES, 10) // 40 images
    await installFixturePicker(page, entries)

    const holdFirstChunk = mockServer.holdNextImageBatch()
    await page.locator('#open-btn').click()
    await page.locator('#consent-accept').click()
    await holdFirstChunk.arrived

    // Pause first so Chunk 1 settles cleanly to 32 / 40, then click Stop
    await page.locator('#embed-toggle-btn').click()
    holdFirstChunk.release()
    await expect(page.locator('#progress-count')).toHaveText('32 / 40', { timeout: 15_000 })

    await page.locator('#cancel-btn').click()
    await expect(page.locator('#status')).toContainText('Stopped')
    await expect(page.locator('#embed-toggle-btn')).toBeVisible()
    await expect(page.locator('#embed-toggle-label')).toHaveText('Resume')
    await expect(page.locator('#cancel-btn')).toBeHidden()

    // Click Resume to embed ONLY the remaining 8 uncached images
    mockServer.resetStats()
    await page.locator('#embed-toggle-btn').click()
    await expect(page.locator('#progress-count')).toHaveText('40 / 40', { timeout: 15_000 })
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    expect(mockServer.stats.totalImagesEmbedded, 'only remaining 8 images sent').toBe(8)

    // Reload page and reopen same folder -> 100% cache hit -> ZERO requests to mock server!
    mockServer.resetStats()
    await page.reload()
    await installFixturePicker(page, entries)
    await page.locator('#open-btn').click()
    await expect(page.locator('#progress-count')).toHaveText('40 / 40', { timeout: 15_000 })
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    expect(mockServer.stats.totalRequests, 'instant cache fast-path makes zero HTTP requests').toBe(0)

    // Clear cache in Settings
    await page.locator('#settings-btn').click()
    await expect(page.locator('#settings-cache-count')).toContainText('40 cached')
    await page.locator('#clear-cache-btn').click()
    await expect(page.locator('#settings-cache-count')).toContainText('0 cached')
    expect(await countIndexedDBVectors(page)).toBe(0)
  })

  test('partially cached folder still maps after two reloads with the remote API down', async ({ page }) => {
    const server = await startMockOpenAIServer(16)
    await page.goto('/')
    await configureRemoteInSettings(page, server.baseUrl)
    const entries = makeFixtureEntries(IMAGE_FIXTURES, 2) // 8 images
    await installFixturePicker(page, entries)
    await page.locator('#open-btn').click()
    await page.locator('#consent-accept').click()
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    await server.close()

    // One extra file that was never embedded
    const more = [...entries, { fixture: IMAGE_FIXTURES[0], name: 'new.jpg', lastModified: 1 }]
    for (let reload = 0; reload < 2; reload++) {
      await page.reload()
      await installFixturePicker(page, more)
      await page.locator('#open-btn').click()
      await expect(page.locator('#status')).toContainText('Error:', { timeout: 30_000 })
      await expect(page.locator('#progress-count')).toHaveText('8 / 9')
      expect(await countIndexedDBVectors(page)).toBe(8)
    }
  })

  test('remembered folder reopens from cache after reload, with or without a permission click', async ({ page }) => {
    const server = await startMockOpenAIServer(16)
    await page.goto('/')
    await configureRemoteInSettings(page, server.baseUrl)
    // A real (OPFS) directory handle, because mock handles cannot be stored in IndexedDB
    await page.evaluate(async (names) => {
      const root = await navigator.storage.getDirectory()
      const dir = await root.getDirectoryHandle('shoot', { create: true })
      for (const name of names) {
        const w = await (await dir.getFileHandle(name, { create: true })).createWritable()
        await w.write(await (await fetch(`/e2e/fixtures/${name}`)).blob())
        await w.close()
      }
      window.showDirectoryPicker = async () => dir
    }, IMAGE_FIXTURES)
    await page.locator('#open-btn').click()
    await page.locator('#consent-accept').click()
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    await server.close()

    // Permission still granted: straight to the map, no click
    await page.reload()
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    await expect(page.locator('#progress-count')).toHaveText('4 / 4')

    // Permission lapsed: one click on Reopen
    await page.addInitScript(() => {
      const proto = FileSystemHandle.prototype as unknown as Record<string, () => Promise<string>>
      proto.queryPermission = async () => 'prompt'
      proto.requestPermission = async () => 'granted'
    })
    await page.reload()
    await expect(page.locator('#reopen-btn')).toHaveText('Reopen “shoot”')
    await page.locator('#reopen-btn').click()
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
  })

  test('viewer opens via canvas tap/keyboard, navigates media, and Find Similar highlights map', async ({ page }, testInfo) => {
    await page.goto('/')
    await configureRemoteInSettings(page, mockServer.baseUrl)

    // First verify real pointer/tap hit-test on a centered 1-photo map
    const single = makeFixtureEntries(['cats.jpg'])
    await installFixturePicker(page, single)
    await page.locator('#open-btn').click()
    await page.locator('#consent-accept').click()
    await expect(page.locator('#progress-count')).toHaveText('1 / 1', { timeout: 15_000 })

    const vp = page.viewportSize()!
    if (testInfo.project.name === 'cpu-mobile') {
      await page.touchscreen.tap(vp.width / 2, vp.height / 2)
    } else {
      await page.mouse.click(vp.width / 2, vp.height / 2)
    }
    await expect(page.locator('#viewer-modal')).toBeVisible()
    await expect(page.locator('#viewer-filename')).toHaveText('cats.jpg')
    await page.locator('#viewer-close').click()
    await expect(page.locator('#viewer-modal')).toBeHidden()

    // Now load all 6 fixtures (4 photos + 2 videos) and test navigation + Find Similar
    await installFixturePicker(page, makeFixtureEntries(ALL_FIXTURES))
    await page.locator('#open-btn').click()
    await expect(page.locator('#progress-count')).toHaveText('6 / 6', { timeout: 20_000 })
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')

    // Select & open via keyboard on desktop, or open via viewer controls after selecting
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('Enter')
    await expect(page.locator('#viewer-modal')).toBeVisible()

    const firstFile = await page.locator('#viewer-filename').textContent()
    await page.locator('#viewer-next-btn').click()
    await expect(page.locator('#viewer-filename')).not.toHaveText(firstFile!)
    await page.locator('#viewer-prev-btn').click()
    await expect(page.locator('#viewer-filename')).toHaveText(firstFile!)

    // Spatial neighbor step button
    await page.locator('#viewer-nav-right').click()
    await expect(page.locator('#viewer-filename')).not.toHaveText(firstFile!)

    // Visual Find Similar closes viewer and activates Clear Similar highlight mode
    await page.locator('#viewer-similar-btn').click()
    await expect(page.locator('#viewer-modal')).toBeHidden()
    await expect(page.locator('#clear-similar-btn')).toBeVisible()

    await page.locator('#clear-similar-btn').click()
    await expect(page.locator('#clear-similar-btn')).toBeHidden()
  })

  test('changing remote API endpoint origin automatically clears stored API key', async ({ page }) => {
    const secondServer = await startMockOpenAIServer(16)
    try {
      await page.goto('/')
      await page.locator('#settings-btn').click()
      await page.locator('#setting-model').selectOption('openai')
      await page.locator('#setting-openai-url').fill(mockServer.baseUrl)
      await page.locator('#setting-openai-model').fill('model-a')
      await page.locator('#setting-openai-key').fill('sk-secret-token-987654')
      await page.locator('#setting-openai-remember').check()
      await page.locator('#settings-save').click()

      expect(await page.evaluate(() => localStorage.getItem('mc_openai_key'))).toBe('sk-secret-token-987654')

      // Change endpoint URL to a different origin (different port) without editing the key field
      await page.locator('#settings-btn').click()
      await page.locator('#setting-openai-url').fill(secondServer.baseUrl)
      await page.locator('#settings-save').click()

      await expect(page.locator('#toast')).toContainText('cleared previous API key')
      const keys = await page.evaluate(() => ({
        local: localStorage.getItem('mc_openai_key'),
        session: sessionStorage.getItem('mc_openai_key')
      }))
      expect(keys).toEqual({ local: null, session: null })
    } finally {
      await secondServer.close()
    }
  })

  test('omlx-style server that rejects content-part wrappers still embeds via items fallback', async ({ page }) => {
    const omlx = await startMockOpenAIServer(16, 'omlx')
    try {
      await page.goto('/')
      await configureRemoteInSettings(page, omlx.baseUrl)
      await installFixturePicker(page, makeFixtureEntries(IMAGE_FIXTURES, 10)) // 40 images
      await page.locator('#open-btn').click()
      await page.locator('#consent-accept').click()
      await expect(page.locator('#progress-count')).toHaveText('40 / 40', { timeout: 15_000 })
      await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
      expect(omlx.stats.totalImagesEmbedded).toBe(40)
    } finally {
      await omlx.close()
    }
  })

  test('overnight batch mode embeds folder into IndexedDB and transitions cleanly to Open on Map', async ({ page }) => {
    await page.goto('/')
    await configureRemoteInSettings(page, mockServer.baseUrl)

    await installFixturePicker(page, makeFixtureEntries(ALL_FIXTURES))
    await page.locator('#overnight-btn').click()
    await expect(page.locator('#overnight')).toBeVisible()

    await page.locator('#overnight-pick-btn').click()
    await expect(page.locator('#overnight-folder-info')).toContainText('6 media files ready')

    // Select only Remote API in Overnight checkboxes
    for (const box of await page.locator('#overnight-models input:checked').all()) await box.uncheck()
    await page.locator('#overnight-models input[value="openai"]').check()

    await page.locator('#overnight-start-btn').click()
    await expect(page.locator('#openai-consent-modal')).toBeVisible()
    await page.locator('#consent-accept').click()

    await expect(page.locator('#overnight-pct')).toHaveText('100%', { timeout: 20_000 })
    await expect(page.locator('#overnight-list')).toContainText('6/6 cached')
    await expect(page.locator('#overnight-list')).toContainText('DONE')
    await expect(page.locator('#overnight-open-map-btn')).toBeVisible()
    expect(await countIndexedDBVectors(page)).toBe(6)

    // Open on Map should load directly from IndexedDB cache with ZERO extra HTTP requests
    mockServer.resetStats()
    await page.locator('#overnight-open-map-btn').click()
    await expect(page.locator('#overnight')).toBeHidden()
    await expect(page.locator('#progress-count')).toHaveText('6 / 6', { timeout: 15_000 })
    await expect(page.locator('#status')).toContainText('Mapped (UMAP)')
    expect(mockServer.stats.totalRequests).toBe(0)
  })

  test('projection worker separates 3,000 vectors via sample+kNN and runs UMAP cleanly', async ({ page }, testInfo) => {
    test.skip(testInfo.project.name !== 'cpu-desktop', 'Stress projection runs once on desktop')
    await page.goto('/')

    const r = await page.evaluate(async () => {
      const { projectInWorker } = await import('/src/projection.ts')
      const makeClustered = (n: number) =>
        Array.from({ length: n }, (_, i) => {
          const v = new Float32Array(16).map((_, k) => (k === i % 3 ? 1 : 0) + 0.05 * Math.sin(i * 7 + k))
          const norm = Math.hypot(...v)
          return v.map((x) => x / norm)
        })

      // 3,000 vectors exercises the 1,500-point sample + kNN placement path
      const pts = await projectInWorker(makeClustered(3000), 'PCA', 15)
      const centre = (g: number) => {
        const own = pts.filter((_, i) => i % 3 === g)
        return [own.reduce((s, p) => s + p[0], 0) / own.length, own.reduce((s, p) => s + p[1], 0) / own.length]
      }
      const c = [0, 1, 2].map(centre)
      const spread = (g: number) =>
        Math.hypot(...pts.filter((_, i) => i % 3 === g).map((p) => Math.hypot(p[0] - c[g][0], p[1] - c[g][1])))

      // Also exercise default UMAP worker path
      const umapPts = await projectInWorker(makeClustered(120), 'UMAP', 10)
      return {
        n: pts.length,
        finite: pts.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])),
        apart: Math.min(Math.hypot(c[0][0] - c[1][0], c[0][1] - c[1][1]), Math.hypot(c[1][0] - c[2][0], c[1][1] - c[2][1])),
        within: Math.max(spread(0), spread(1), spread(2)) / Math.sqrt(3000 / 3),
        umapCount: umapPts.length,
        umapFinite: umapPts.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]))
      }
    })

    expect(r.n).toBe(3000)
    expect(r.finite).toBe(true)
    expect(r.apart, 'clusters remain separated').toBeGreaterThan(r.within)
    expect(r.umapCount).toBe(120)
    expect(r.umapFinite).toBe(true)
  })
})
