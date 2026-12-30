import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { timingSafeEqual } from 'node:crypto';

const target = process.env.TUNE_CONTROL_URL || 'http://127.0.0.1:8001';
const proxy = Object.fromEntries(['/v1', '/auth', '/docs', '/openapi.json', '/healthz'].map((path) => [path, { target }]));
const password = process.env.TUNE_PREVIEW_PASSWORD;

function previewAccess(password) {
  const proof = Buffer.from('Basic ' + Buffer.from('finetune:' + password).toString('base64'));
  return {
    name: 'finetune-preview-access',
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => {
        const path = req.url.split('?')[0];
        // Prediction requests use their own endpoint keys.
        if (path.startsWith('/v1/device-worker/')) return next();
        if (path === '/healthz' || /^\/v1\/endpoints\/ep_[a-f0-9]+\/predict$/.test(path)) return next();
        const actual = Buffer.from(req.headers.authorization || '');
        if (actual.length === proof.length && timingSafeEqual(actual, proof)) return next();
        res.writeHead(401, { 'WWW-Authenticate': 'Basic realm="Finetune Studio"', 'Cache-Control': 'no-store' });
        res.end('Sign in to the Finetune Studio preview.');
      });
    },
  };
}

export default defineConfig({
  plugins: password ? [react(), previewAccess(password)] : [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy,
  },
  preview: {
    proxy,
    allowedHosts: password ? true : undefined,
  },
});
