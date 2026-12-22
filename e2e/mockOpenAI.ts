import http from 'node:http'

export interface MockOpenAIServer {
  baseUrl: string
  origin: string
  host: string
  stats: {
    totalRequests: number
    probeRequests: number
    imageRequests: number
    totalImagesEmbedded: number
    lastAuthHeader: string | null
  }
  resetStats: () => void
  setDelay: (ms: number) => void
  /** Hold the next image-embedding HTTP response until `release()` is called. */
  holdNextImageBatch: () => { arrived: Promise<void>; release: () => void }
  close: () => Promise<void>
}

function deterministicVector(seedStr: string, dim: number): number[] {
  // FNV-1a hash seeded into a deterministic PRNG -> unit vector
  let h = 2166136261
  for (let i = 0; i < seedStr.length; i++) {
    h ^= seedStr.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  const vec = new Array<number>(dim)
  let sumSq = 0
  for (let i = 0; i < dim; i++) {
    h = (Math.imul(h, 1664525) + 1013904223) >>> 0
    const val = (h / 0xffffffff) * 2 - 1
    vec[i] = val
    sumSq += val * val
  }
  const inv = 1 / (Math.sqrt(sumSq) || 1)
  return vec.map((v) => v * inv)
}

/** `omlx` mimics omlx: a list of objects in `input` is rejected; image batches go in `items`. */
export async function startMockOpenAIServer(dim = 16, flavor: 'openai' | 'omlx' = 'openai'): Promise<MockOpenAIServer> {
  const stats = {
    totalRequests: 0,
    probeRequests: 0,
    imageRequests: 0,
    totalImagesEmbedded: 0,
    lastAuthHeader: null as string | null
  }

  let delayMs = 0
  let pendingHold: { onArrive: () => void; gate: Promise<void> } | null = null

  const server = http.createServer(async (req, res) => {
    res.setHeader('Access-Control-Allow-Origin', '*')
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization')

    if (req.method === 'OPTIONS') {
      res.writeHead(204)
      res.end()
      return
    }

    if (req.method !== 'POST' || !req.url?.endsWith('/embeddings')) {
      res.writeHead(404, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Not found' }))
      return
    }

    const chunks: Buffer[] = []
    for await (const c of req) chunks.push(c as Buffer)
    let body: { input?: unknown[]; items?: unknown[]; model?: string }
    try {
      body = JSON.parse(Buffer.concat(chunks).toString('utf8'))
    } catch {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: 'Invalid JSON' }))
      return
    }

    stats.totalRequests++
    stats.lastAuthHeader = typeof req.headers.authorization === 'string' ? req.headers.authorization : null

    if (flavor === 'omlx' && Array.isArray(body.input) && body.input.some((i) => typeof i !== 'string')) {
      res.writeHead(400, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ message: 'Unsupported embedding content part type: None', type: 'invalid_request_error' }))
      return
    }
    const inputs = Array.isArray(body.input) ? body.input : Array.isArray(body.items) ? body.items : []
    const isProbe = inputs.length === 1 && typeof inputs[0] === 'string'

    if (isProbe) {
      stats.probeRequests++
    } else {
      stats.imageRequests++
      stats.totalImagesEmbedded += inputs.length
      if (pendingHold) {
        const hold = pendingHold
        pendingHold = null
        hold.onArrive()
        await hold.gate
      } else if (delayMs > 0) {
        await new Promise((r) => setTimeout(r, delayMs))
      }
    }

    const data = inputs.map((item, index) => {
      const seed =
        typeof item === 'string'
          ? item
          : JSON.stringify(item).slice(0, 512) + ':' + JSON.stringify(item).length
      return { index, embedding: deterministicVector(seed, dim) }
    })

    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ data }))
  })

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  const addr = server.address() as { port: number }
  const host = `127.0.0.1:${addr.port}`
  const origin = `http://${host}`
  const baseUrl = `${origin}/v1`

  return {
    baseUrl,
    origin,
    host,
    stats,
    resetStats() {
      stats.totalRequests = 0
      stats.probeRequests = 0
      stats.imageRequests = 0
      stats.totalImagesEmbedded = 0
      stats.lastAuthHeader = null
    },
    setDelay(ms: number) {
      delayMs = ms
    },
    holdNextImageBatch() {
      let onArrive!: () => void
      let release!: () => void
      const arrived = new Promise<void>((r) => {
        onArrive = r
      })
      const gate = new Promise<void>((r) => {
        release = r
      })
      pendingHold = { onArrive, gate }
      return { arrived, release }
    },
    close() {
      return new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()))
        // A socket the browser opened but never used would otherwise stall close() for a minute
        server.closeAllConnections()
      })
    }
  }
}
