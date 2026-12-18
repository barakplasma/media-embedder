# Media Clusterer 📸 🎥 ✨

A **zero-server**, local AI media explorer that runs entirely in your browser. It embeds your photos and videos on your own device (**WebNN** on an NPU, GPU or CPU, then **WebGPU**, then plain CPU), lays them out on a 2D map so similar media sit together, and lets you search them by description.

Try it: <https://barakplasma.github.io/media-embedder/>

---

![demo of the media clusterer based on https://www.kaggle.com/datasets/heavensky/image-dataset-for-unsupervised-clustering?resource=download](https://github.com/user-attachments/assets/db8520e5-b937-4f1b-b28e-df0c52821c0a)

---

## 🚀 Key Features

- **Semantic search**: find photos and videos by description (e.g. "surfing at sunset") with multimodal embeddings.
- **Find similar**: open any file and show the media closest to it.
- **Video support**: MP4 and WEBM; frames are sampled for embedding and thumbnails.
- **Privacy first**: no media leaves your device unless you pick the Remote API model.
- **Most native AI path**: WebNN first (NPU → GPU → CPU), then WebGPU, then CPU.
- **Infinite canvas**: pan and zoom across thousands of files.
- **Projections**: UMAP, t-SNE or PCA, computed in a worker.
- **Smart caching**: embeddings are kept in IndexedDB, so re-opening a folder is instant; embedding can be paused and resumed.
- **Viewer-only mode**: skip AI and browse a folder grid straight away.
- **Overnight mode**: a dimmed screen for long embedding runs.

## 🧠 Models

| Model                          | Best for                                                                     | Runs on                  |
|--------------------------------|------------------------------------------------------------------------------|--------------------------|
| **EmbeddingGemma 2** (default) | general visual content and scenes; images, video and text in one 768-d space | WebNN fp16, or WebGPU q4 |
| **Sapiens2 fp16**              | human pose, clothes and proportions                                          | browser                  |
| **Sapiens2 int8**              | lighter human model (116 MB)                                                 | browser                  |
| **Remote API**                 | any OpenAI-compatible `/v1/embeddings` server (e.g. self-hosted)             | your server              |

EmbeddingGemma 2 has a compute budget: **Light** (70 image tokens, faster, less VRAM), **Full** (280 tokens, most detail) or **Auto** (Light on mobile, Full on desktop).

### How the backend is chosen

```mermaid
flowchart TD
  S[Device check, no downloads] --> W{WebNN contexts and<br/>no usable WebGPU or PowerVR GPU?}
  W -- yes --> N["EmbeddingGemma 2 fp16 on WebNN<br/>NPU → GPU → CPU"]
  W -- no --> G{WebGPU available?}
  G -- yes --> Q[EmbeddingGemma 2 on WebGPU]
  G -- no --> C[CPU / WASM]
```

PowerVR GPUs (e.g. Pixel 10) take ~330 s per photo on WebGPU versus ~3 s on WebNN, so they always use WebNN.

## 🔧 Keyboard Shortcuts

On the map:

- **Arrow keys / WASD**: move the selection to the nearest file in that direction
- **Mouse wheel**: zoom
- **Enter**: open the selected file
- **Escape**: clear a "find similar" view
- **Space**: pause or resume embedding

In the viewer:

- **Arrow keys / WASD**: move to the neighbouring file
- **n / p**: next / previous file

## 📋 Settings

- **Embedding model** and **EmbeddingGemma 2 compute budget**
- **2D map projection**: UMAP, t-SNE or PCA
- **Map spacing** and **visible thumbnail budget** (render performance)
- **Max upload longest edge**: image size sent to the Remote API
- **Remote API** base URL, model ID and key (key kept per session unless you choose to remember it)
- **Custom Hugging Face mirror / proxy** for model downloads
- **Loop videos in viewer**
- **Viewer-only mode**
- **Disable error & performance telemetry**

## 🐞 Error reporting

Crashes, `console.error` calls and GPU device-loss reports are sent to a self-hosted, Sentry-compatible Rustrak instance with `@sentry/browser` (`src/sentry.ts`). No PII is sent, nothing is sent from `localhost`, and you can turn it off in Settings.

## 🛠️ Technology Stack

- **Language**: TypeScript (strict)
- **AI engine**: [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) (WebNN, WebGPU, WASM) and [Transformers.js](https://huggingface.co/docs/transformers.js)
- **Default model**: [EmbeddingGemma 2](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
- **Projections**: [DruidJS](https://github.com/saehm/DruidJS)
- **Build tool**: [Vite](https://vitejs.dev/)
- **Hosting**: GitHub Pages (`main`), Cloudflare Pages (previews)

## 📦 Project Structure

```text
index.html             — UI: toolbar, map, viewer, settings and consent dialogs
src/
  app.ts               — App wiring, keyboard handling, embedding runs
  models.ts            — Model descriptors and WebNN / WebGPU detection
  embedder.ts          — Main-thread facade over the embedding worker
  embedWorker.ts       — Inference worker (Transformers.js / onnxruntime-web)
  vlmWebnn.ts          — EmbeddingGemma 2 on WebNN
  openaiCompat.ts      — Remote OpenAI-compatible embeddings client
  projection.ts        — Facade over projectionWorker.ts (UMAP / t-SNE / PCA)
  mapCanvas.ts         — Infinite canvas rendering and culling
  viewer.ts            — Full-screen media viewer
  media.ts             — File loading, video frames, thumbnails
  overnight.ts         — Overnight (dimmed) mode
  db.ts                — IndexedDB cache
  sentry.ts            — Error and performance reporting
public/models/         — Graphs this site serves itself
e2e/                   — Playwright tests
bench/                 — Model and canvas benchmarks
docs/adr/              — Architecture decision records
```

## 👨‍💻 Development

```bash
npm ci
npm run dev
```

### Tests

```bash
npm test             # CPU-only end-to-end checks (desktop + mobile), no GPU needed
npm run test:gpu     # WebGPU desktop and WebNN mobile, needs real hardware
```

See `AGENT.md` for the full test matrix.

### Build & Deploy

```bash
npm run build
```

Pushing to `main` deploys to GitHub Pages (`.github/workflows/pages.yml`). `npm run deploy` publishes to Cloudflare Pages by hand.

---

*Built with ❤️ for privacy and high-performance web computing.*
