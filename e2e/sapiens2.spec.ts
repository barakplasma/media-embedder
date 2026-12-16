import { test, expect } from '@playwright/test'

const FIXTURES = ['cats.jpg', 'tiger.png', 'football.webp', 'butterfly.jpg']

/**
 * Opt-in real-model Sapiens2 int8 spec (works on WebGPU or multithreaded WASM).
 * Run via: npx playwright test --project=sapiens2
 */
test('Sapiens2 int8 embeds fixture photos off-main-thread with aspect-preserving letterboxing', async ({ page }) => {
  await page.goto('/')
  await page.locator('#model-quick').selectOption('sapiens2-int8')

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
  await expect(page.locator('#progress-count')).toHaveText('4 / 4', { timeout: 10 * 60_000 })
  await expect(page.locator('#status')).toContainText('Mapped (UMAP)', { timeout: 60_000 })

  const stored = await page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const r = indexedDB.open('photo-organizer-v1', 2)
      r.onsuccess = () => resolve(r.result)
      r.onerror = () => reject(r.error)
    })
    const entries: Array<{ key: string; len: number; norm: number }> = await new Promise((resolve) => {
      const out: Array<{ key: string; len: number; norm: number }> = []
      const req = db.transaction('embeddings', 'readonly').objectStore('embeddings').openCursor()
      req.onsuccess = () => {
        const cur = req.result
        if (!cur) return resolve(out)
        const v = cur.value as Float32Array
        out.push({ key: String(cur.key), len: v.length, norm: Math.hypot(...v) })
        cur.continue()
      }
    })
    return entries.filter((e) => e.key.startsWith('@sapiens2-lb-int8/'))
  })

  expect(stored).toHaveLength(4)
  for (const e of stored) {
    expect(e.len).toBe(768)
    expect(e.norm).toBeGreaterThan(0.98)
    expect(e.norm).toBeLessThan(1.02)
  }
})
