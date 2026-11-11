import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/gpu",
  timeout: 90_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  use: {
    browserName: "chromium",
    channel: "chrome",
    headless: process.env.GPU_HEADLESS === "1",
    launchOptions: { args: process.env.GPU_HEADLESS === "1" ? ["--enable-unsafe-webgpu"] : [] },
    baseURL: "http://127.0.0.1:5173",
    viewport: { width: 1280, height: 800 },
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run dev -- --host 127.0.0.1 --port 5173 --strictPort",
    url: "http://127.0.0.1:5173",
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
