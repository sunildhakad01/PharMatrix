import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 120_000,
  expect: { timeout: 60_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:4173/PharMatrix/',
    trace: 'off',
    // Use the Chromium already on the machine. The bundled download expects a
    // headless-shell build that is not present, and PLAYWRIGHT_CHROMIUM_PATH
    // lets CI point at whichever binary the runner provides.
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH ?? '/opt/pw-browsers/chromium',
      args: ['--headless=new', '--no-sandbox'],
    },
  },
  webServer: {
    command: 'npm run preview -- --port 4173 --host 127.0.0.1',
    url: 'http://127.0.0.1:4173/PharMatrix/',
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
