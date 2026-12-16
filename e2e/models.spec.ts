import { test, expect } from '@playwright/test'

const FIXTURES = ['cats.jpg', 'tiger.png', 'football.webp', 'butterfly.jpg', 'cats.mp4', 'tiger.webm']

/**
 * Opt-in real-model EmbeddingGemma 2 tests for macOS WebGPU (`desktop-gpu`) and WebNN (`mobile-webnn`).
 * Run via: npx playwright test --project=desktop-gpu  OR  --project=mobile-webnn
 */
test('EmbeddingGemma 2 embeds fixture photos & videos into 768-dim unit vectors and groups matching subjects', async ({
  page
}, testInfo) => {
  const isWebnn = testInfo.project.name === 'mobile-webnn'
  page.on('pageerror', (e) => console.log('[pageerror]', e.message))

  await page.goto('/')

  if (isWebnn) {
    expect(await page.evaluate(() => 'ml' in navigator), 'browser has WebNN').toBe(true)
  } else {
    const adapter = await page.evaluate(async () => {
      const a = await navigator.gpu?.requestAdapter()
      return a && { vendor: a.info.vendor, fallback: a.info.isFallbackAdapter }
    })
    expect(adapter, 'browser has WebGPU adapter').toBeTruthy()
    if (!process.env.SWIFTSHADER) expect(adapter!.fallback).toBe(false)
  }

  await page.evaluate((names) => {
    const w = window as unknown as { showDirectoryPicker?: () => Promise<unknown> }
    w.showDirectoryPicker = async () => {
      const handles = await Promise.all(
        names.map(async (name, i) => {
          const blob = await (await fetch(`/e2e/fixtures/${name}`)).blob()
          const file = new File([blob], name, { type: blob.type, lastModified: 1e12 + i * 1000 })
          return [name, { kind: 'file', name, getFile: async () => file }] as const
        })
      )
      return {
        kind: 'directory',
        name: 'fixtures',
        async *[Symbol.asyncIterator]() {
          for (const h of handles) yield h
        }
      }
    }
  }, FIXTURES)

  await page.locator('#empty-open-btn').click()
  await expect(page.locator('#progress-count')).toHaveText('6 / 6', { timeout: 20 * 60_000 })
  await expect(page.locator('#status')).toContainText('Mapped (UMAP)', { timeout: 60_000 })
  if (isWebnn) {
    await expect(page.locator('#device-badge')).toContainText(/WEBNN/i)
  }

  const stored = await page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const r = indexedDB.open('photo-organizer-v1', 2)
      r.onsuccess = () => resolve(r.result)
      r.onerror = () => reject(r.error)
    })
    const entries: Array<{ key: string; vec: number[] }> = await new Promise((resolve) => {
      const out: Array<{ key: string; vec: number[] }> = []
      const req = db.transaction('embeddings', 'readonly').objectStore('embeddings').openCursor()
      req.onsuccess = () => {
        const cur = req.result
        if (!cur) return resolve(out)
        const v = cur.value as Float32Array
        out.push({ key: String(cur.key), vec: Array.from(v) })
        cur.continue()
      }
    })
    return entries.filter((e) => e.key.startsWith('@embeddinggemma2'))
  })

  expect(stored).toHaveLength(6)
  for (const e of stored) {
    expect(e.vec).toHaveLength(768)
    const norm = Math.hypot(...e.vec)
    expect(norm, `unit vector norm for ${e.key}`).toBeGreaterThan(0.98)
    expect(norm, `unit vector norm for ${e.key}`).toBeLessThan(1.02)
  }

  // Visual similarity check: cats.jpg should be closer to cats.mp4 than to football.webp
  const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0)
  const byName = (n: string) => stored.find((e) => e.key.includes(`/${n}:`))!.vec
  expect(dot(byName('cats.jpg'), byName('cats.mp4'))).toBeGreaterThan(dot(byName('cats.jpg'), byName('football.webp')))
  expect(dot(byName('tiger.png'), byName('tiger.webm'))).toBeGreaterThan(dot(byName('tiger.png'), byName('football.webp')))
})
