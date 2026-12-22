import { readFileSync } from 'fs';
import { defineConfig } from 'vite';
import { execSync } from 'child_process';

const getGitInfo = (cmd: string, envVar?: string) => {
  if (envVar && process.env[envVar]) return process.env[envVar];
  try {
    return execSync(cmd, { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
  } catch {
    return 'unknown';
  }
};

const gitBranch =
  getGitInfo('git rev-parse --abbrev-ref HEAD', 'GITHUB_HEAD_REF') ||
  getGitInfo('git rev-parse --abbrev-ref HEAD', 'GITHUB_REF_NAME');
const gitCommit = getGitInfo('git rev-parse --short HEAD', 'GITHUB_SHA')?.substring(0, 7);
const appVersion = JSON.parse(readFileSync('./package.json', 'utf-8')).version as string;

// onnxruntime-web WASM files are loaded at runtime from CDN via ort.env.wasm.wasmPaths
// (set in src/embedWorker.ts) to keep the bundle small and under Pages 25 MiB file limit.
const excludeOrtWasm = {
  name: 'exclude-ort-wasm',
  generateBundle(_: unknown, bundle: Record<string, { fileName?: string }>) {
    for (const key of Object.keys(bundle)) {
      if (bundle[key].fileName?.includes('ort-wasm')) {
        delete bundle[key];
      }
    }
  },
};

export default defineConfig({
  base: process.env.BASE_PATH || '/',
  define: {
    __GIT_BRANCH__: JSON.stringify(gitBranch),
    __GIT_COMMIT__: JSON.stringify(gitCommit),
    __APP_VERSION__: JSON.stringify(appVersion),
  },
  plugins: [excludeOrtWasm],
  // Only the inference worker imports these, so Vite found them late and reloaded the page mid-run
  optimizeDeps: { include: ['@huggingface/transformers', 'onnxruntime-web'] },
  server: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
  },
  build: {
    sourcemap: true,
    rollupOptions: {
      input: { main: 'index.html' },
    },
  },
});
