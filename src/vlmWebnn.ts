/**
 * EmbeddingGemma 2 on WebNN (NPU -> GPU -> CPU), for mobile GPUs too slow for WebGPU
 * (e.g. Pixel 10 PowerVR: ~330s/photo on WebGPU vs ~3s/photo on WebNN).
 */

import * as ort from 'onnxruntime-web'
import type { EmbeddingGemmaConfig, WebnnDevice } from './types'

const GRAPH_URL = `${import.meta.env.BASE_URL}models/embeddinggemma2-webnn/model_fp16_noembed.onnx`
const EMBED_OFFSET = 1024
const EMBED_ROWS = 262144
const EMBED_WIDTH = 512
const FEATURE_WIDTH = 512

ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`

type Progress = (file: string, loaded: number, total: number) => void

interface ProcTensor {
  type: ort.Tensor.Type
  data: ort.Tensor.DataType
  dims: number[]
}

export type WebnnModel = ((
  inputs: Record<string, unknown>
) => Promise<{ sentence_embedding: { data: Float32Array; dims: number[] } }>) & {
  dispose: () => Promise<void>
}

async function fetchFile(url: string, file: string, progress: Progress): Promise<Uint8Array> {
  const cache = await caches.open('eg2-webnn').catch(() => null)
  const hit = await cache?.match(url)
  const res = hit ?? (await fetch(url))
  if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`)
  if (res.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`${file} is not deployed`)
  }
  const putting = hit ? null : cache?.put(url, res.clone()).catch(() => {})
  const total = Number(res.headers.get('content-length')) || 0
  let out = new Uint8Array(total)
  let loaded = 0
  const reader = res.body!.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (loaded + value.byteLength > out.byteLength) {
      const grown = new Uint8Array(Math.max(out.byteLength * 2, loaded + value.byteLength))
      grown.set(out.subarray(0, loaded))
      out = grown
    }
    out.set(value, loaded)
    loaded += value.byteLength
    progress(file, loaded, total)
  }
  await putting
  return loaded === out.byteLength ? out : out.slice(0, loaded)
}

const toOrt = (x: unknown) => {
  const t = x as ProcTensor
  return new ort.Tensor(t.type, t.data, t.dims)
}

export async function loadWebnnModel(
  cfg: EmbeddingGemmaConfig,
  remoteHost: string,
  patches: number,
  progress: Progress
): Promise<{ model: WebnnModel; device: WebnnDevice }> {
  const base = `${remoteHost}/${cfg.repo}/resolve/main/onnx/`
  const devices: WebnnDevice[] = cfg.webnnDevices?.length ? cfg.webnnDevices : ['npu', 'gpu', 'cpu']
  const options = {
    freeDimensionOverrides: {
      s11: 1,
      s35: patches,
      batch_size: 1,
      sequence_length: cfg.fixedSeqLen ?? 296,
      num_audio_tokens: 0
    }
  }

  let rejectBuild: (e: unknown) => void = () => {}
  const onRejection = (e: PromiseRejectionEvent) => rejectBuild(e.reason)
  self.addEventListener('unhandledrejection', onRejection)
  let used = 0

  const create = async (graph: Uint8Array, file: string, data: Uint8Array) => {
    const errors: string[] = []
    for (let i = 0; i < devices.length; i++) {
      const buildFailed = new Promise<never>((_, reject) => (rejectBuild = reject))
      try {
        const session = await Promise.race([
          ort.InferenceSession.create(graph, {
            ...options,
            executionProviders: [{ name: 'webnn', deviceType: devices[i] }],
            externalData: [{ path: file, data }]
          }),
          buildFailed
        ])
        used = Math.max(used, i)
        return session
      } catch (e) {
        errors.push(`${devices[i]}: ${(e as Error)?.message ?? e}`)
      }
    }
    throw new Error(`WebNN could not build ${file} on any device (${errors.join('; ')})`)
  }

  let vision: ort.InferenceSession
  let text: ort.InferenceSession
  let table: Uint16Array
  try {
    vision = await create(
      await fetchFile(`${base}vision_encoder_fp16.onnx`, 'vision_encoder_fp16.onnx', progress),
      'vision_encoder_fp16.onnx_data',
      await fetchFile(`${base}vision_encoder_fp16.onnx_data`, 'vision_encoder_fp16.onnx_data', progress)
    )
    const graph = await fetchFile(GRAPH_URL, 'model_fp16_noembed.onnx', progress)
    const data = await fetchFile(`${base}model_fp16.onnx_data`, 'model_fp16.onnx_data', progress)
    table = new Uint16Array(data.slice(EMBED_OFFSET, EMBED_OFFSET + EMBED_ROWS * EMBED_WIDTH * 2).buffer)
    text = await create(graph, 'model_fp16.onnx_data', data)
  } finally {
    self.removeEventListener('unhandledrejection', onRejection)
  }

  const empty = new ort.Tensor('float32', new Float32Array(0), [0, FEATURE_WIDTH])

  async function features(pixels: unknown, positions: unknown): Promise<ort.Tensor> {
    const pv = pixels as ProcTensor
    const pos = positions as ProcTensor
    const [n, p, w] = pv.dims
    const parts: Float32Array[] = []
    for (let i = 0; i < n; i++) {
      const out = await vision.run({
        pixel_values: new ort.Tensor(
          'float32',
          (pv.data as Float32Array).subarray(i * p * w, (i + 1) * p * w),
          [1, p, w]
        ),
        pixel_position_ids: new ort.Tensor(
          'int64',
          (pos.data as BigInt64Array).subarray(i * p * 2, (i + 1) * p * 2),
          [1, p, 2]
        )
      })
      parts.push(out.image_features.data as Float32Array)
    }
    if (n === 1) return new ort.Tensor('float32', parts[0], [parts[0].length / FEATURE_WIDTH, FEATURE_WIDTH])
    const all = new Float32Array(parts.reduce((a, x) => a + x.length, 0))
    let at = 0
    for (const x of parts) {
      all.set(x, at)
      at += x.length
    }
    return new ort.Tensor('float32', all, [all.length / FEATURE_WIDTH, FEATURE_WIDTH])
  }

  const model = (async (inputs: Record<string, unknown>) => {
    const ids = toOrt(inputs.input_ids)
    const idData = ids.data as BigInt64Array
    const rows = new Uint16Array(idData.length * EMBED_WIDTH)
    for (let i = 0; i < idData.length; i++) {
      const id = Number(idData[i])
      rows.set(table.subarray(id * EMBED_WIDTH, (id + 1) * EMBED_WIDTH), i * EMBED_WIDTH)
    }
    const out = await text.run({
      inputs_embeds: new ort.Tensor('float16', rows, [...ids.dims, EMBED_WIDTH]),
      input_ids: ids,
      attention_mask: toOrt(inputs.attention_mask),
      image_features: inputs.pixel_values ? await features(inputs.pixel_values, inputs.image_position_ids) : empty,
      video_features: inputs.pixel_values_videos
        ? await features(inputs.pixel_values_videos, inputs.video_position_ids)
        : empty,
      audio_features: empty
    })
    const emb = out.sentence_embedding
    return { sentence_embedding: { data: emb.data as Float32Array, dims: [...emb.dims] } }
  }) as WebnnModel

  model.dispose = async () => {
    await Promise.allSettled([vision.release(), text.release()])
  }
  return { model, device: devices[used] }
}
