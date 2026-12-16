import { defineConfig } from '@playwright/test'

const swiftshader = process.env.SWIFTSHADER
const PIXEL_UA =
  'Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Mobile Safari/537.36'

const gpuRetries = process.env.CI ? 1 : 0

const gpuUse = swiftshader
  ? {
      launchOptions: {
        executablePath: swiftshader,
        args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader']
      }
    }
  : { channel: 'chrome' as const }

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:3000'
  },
  webServer: {
    command: 'npx vite --host 127.0.0.1 --port 3000 --strictPort',
    url: 'http://127.0.0.1:3000',
    reuseExistingServer: !process.env.CI,
    timeout: 60_000
  },
  projects: [
    // Fast default E2E suite (no GPU or model downloads): desktop + mobile phone
    {
      name: 'cpu-desktop',
      testMatch: ['app.spec.ts', 'cull.spec.ts'],
      use: {
        viewport: { width: 1280, height: 800 }
      }
    },
    {
      name: 'cpu-mobile',
      testMatch: ['app.spec.ts'],
      use: {
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
        userAgent: PIXEL_UA
      }
    },
    // Opt-in real model suites (WebGPU, WebNN, Sapiens2)
    {
      name: 'desktop-gpu',
      testMatch: 'models.spec.ts',
      timeout: 30 * 60_000,
      retries: gpuRetries,
      use: gpuUse
    },
    {
      name: 'mobile-webnn',
      testMatch: 'models.spec.ts',
      timeout: 30 * 60_000,
      retries: gpuRetries,
      use: {
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
        userAgent: PIXEL_UA,
        launchOptions: {
          ...(swiftshader ? { executablePath: swiftshader } : {}),
          args: ['--enable-features=WebMachineLearningNeuralNetwork']
        }
      }
    },
    {
      name: 'sapiens2',
      testMatch: 'sapiens2.spec.ts',
      timeout: 15 * 60_000,
      retries: gpuRetries,
      use: {
        viewport: { width: 1280, height: 800 }
      }
    }
  ]
})
