import { existsSync } from 'node:fs';

import { defineConfig } from '@playwright/test';

// Prefer an explicitly configured browser, then one this machine already has,
// and otherwise let Playwright use the build it downloaded. Checking for the
// file rather than reading an env var means CI needs no override and a blank
// variable cannot turn into an empty executablePath.
const chromiumPath =
  process.env.PLAYWRIGHT_CHROMIUM_PATH ||
  (existsSync('/opt/pw-browsers/chromium') ? '/opt/pw-browsers/chromium' : undefined);

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 120_000,
  expect: { timeout: 60_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: process.env.E2E_BASE_URL || 'http://127.0.0.1:4173/',
    trace: 'off',
    launchOptions: {
      ...(chromiumPath ? { executablePath: chromiumPath } : {}),
      args: ['--headless=new', '--no-sandbox'],
    },
  },
  webServer: {
    command: 'npm run preview -- --port 4173 --host 127.0.0.1',
    url: process.env.E2E_BASE_URL || 'http://127.0.0.1:4173/',
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
