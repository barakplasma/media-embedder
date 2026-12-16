import * as Sentry from '@sentry/browser'
import { captureConsoleIntegration } from '@sentry/browser'

const LOCAL_HOSTS = new Set(['localhost', '127.0.0.1', '::1', '0.0.0.0'])

function readDoNotTrack(): boolean {
  try {
    const raw = localStorage.getItem('mc_settings')
    return raw ? Boolean(JSON.parse(raw).doNotTrack) : false
  } catch {
    return false
  }
}

export function initSentry(): void {
  Sentry.init({
    dsn: 'https://8d5db9571d3d482f8166c55c2ffaf1bd@rustrak.526462738.xyz/8',
    release: __APP_VERSION__,
    enabled: !readDoNotTrack() && !LOCAL_HOSTS.has(location.hostname),
    sendDefaultPii: false,
    integrations: [captureConsoleIntegration({ levels: ['error'] })]
  })
}

export async function reportGpuFailure(model: string, done: number, total: number, reason: string): Promise<void> {
  try {
    const gpu = await navigator.gpu?.requestAdapter().catch(() => null)
    Sentry.setContext('gpu', {
      vendor: gpu?.info?.vendor,
      architecture: gpu?.info?.architecture,
      device: gpu?.info?.device,
      description: gpu?.info?.description,
      maxBufferSize: gpu?.limits?.maxBufferSize,
      maxStorageBufferBindingSize: gpu?.limits?.maxStorageBufferBindingSize,
      deviceMemoryGB: (navigator as Navigator & { deviceMemory?: number }).deviceMemory,
      reason: reason.slice(0, 300)
    })
  } catch {
    /* best-effort context */
  }
  console.error(`GPU device lost while embedding: ${model}, ${done}/${total} files`)
}

export function reportPerformanceMetric(
  model: string,
  device: string,
  embedded: number,
  elapsedSec: number
): void {
  if (embedded < 5 || elapsedSec <= 0) return
  Sentry.setContext('performance', {
    model,
    device,
    embedded,
    elapsedSec: Number(elapsedSec.toFixed(2)),
    filesPerSec: Number((embedded / elapsedSec).toFixed(2))
  })
}

initSentry()
