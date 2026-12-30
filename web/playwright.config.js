import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  timeout: 100_000,
  workers: 1,
  use: {
    baseURL: process.env.TUNE_WEB_URL || 'http://127.0.0.1:5173',
    viewport: { width: 1440, height: 960 },
    trace: 'retain-on-failure',
  },
});
