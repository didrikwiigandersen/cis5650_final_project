import { chromium } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { mkdir, rename, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { arch, cpus, platform, release } from "node:os";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";
import { createServer } from "vite";

const defaultOutput = "test-results/forecast/benchmark.json";
const { values } = parseArgs({
  options: {
    warmups: { type: "string", default: "10" },
    samples: { type: "string", default: "100" },
    output: { type: "string", default: defaultOutput },
    "no-timestamps": { type: "boolean" },
    help: { type: "boolean", short: "h" },
  },
});

if (values.help) {
  console.log(`Usage: GPU_HEADLESS=1 npm run benchmark:forecast -- [options]

  --warmups <integer>  Warmup decisions per mode (default 10)
  --samples <integer>  Measured decisions per mode (default 100)
  --output <path>      JSON report path (default ${defaultOutput})
  --no-timestamps      Skip separate GPU timestamp trials

The benchmark runs in headless Chrome by default. Set GPU_HEADLESS=0 to open a Chrome window.`);
} else {
  if (!values.output.trim()) throw new RangeError("--output must be a nonempty path.");
  await run({
    warmups: readInteger("warmups", values.warmups, 0),
    samples: readInteger("samples", values.samples, 1),
    timestamps: !values["no-timestamps"],
  }, resolve(values.output));
}

function readInteger(option, value, min) {
  const number = Number(value);
  if (!value.trim() || !Number.isSafeInteger(number) || number < min) {
    throw new RangeError(`--${option} must be an integer of at least ${min}.`);
  }
  return number;
}

function revision() {
  const git = (...args) => execFileSync("git", args, { encoding: "utf8" });
  const paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
    "src/trafficForecast", "src/graphics/gpuShader.ts", "tests/benchmarks/forecast",
    "package.json", "package-lock.json", "tsconfig.json").split("\0").filter(Boolean);
  const hashedSources = [...new Set(paths)].sort();
  const hash = createHash("sha256");
  for (const path of hashedSources) {
    const content = readFileSync(path);
    hash.update(JSON.stringify([path, content.byteLength])).update(content);
  }
  return {
    commit: git("rev-parse", "HEAD").trim(),
    dirty: Boolean(git("status", "--porcelain").trim()),
    sourceSha256: hash.digest("hex"),
    hashedSources,
  };
}

async function saveReport(path, report) {
  await mkdir(dirname(path), { recursive: true });
  const staging = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(staging, JSON.stringify(report, null, 2) + "\n", "utf8");
    await rename(staging, path);
  } finally {
    await rm(staging, { force: true });
  }
}

function printReport(report, output) {
  const actions = ["hold", "switch"];
  const rows = [];
  for (const scenario of report.scenarios) {
    const [index, ...winner] = scenario.reference.winner;
    const description = scenario.name === "scale"
      ? "three-junction scale case"
      : `${scenario.name} connecting block (${scenario.counts[1]}/10)`;
    console.log(`${description}: candidate ${index}, delays [${scenario.winningDelays.join(", ")}] s, actions [${winner.slice(0, scenario.junctionCount).map(action => actions[action]).join(", ")}], score ${scenario.reference.scores[index]}.`);

    for (const timing of scenario.timings) {
      rows.push({
        scenario: scenario.name,
        plans: scenario.candidateCount,
        mode: timing.mode,
        "median (ms)": timing.wall.medianMs.toFixed(3),
        "p95 (ms)": timing.wall.p95Ms.toFixed(3),
        "forecasts/s": Math.round(timing.forecastsPerSecond),
        "GPU median (ms)": timing.gpu?.medianMs.toFixed(3) ?? "unavailable",
      });
    }
  }
  console.table(rows);
  console.log(`Saved report to ${output}`);
}

async function run(options, output) {
  const source = revision();
  const host = "127.0.0.1";
  const server = await createServer({ configFile: false, server: { host, port: 5175, strictPort: true } });
  const headless = process.env.GPU_HEADLESS !== "0";
  const launchOptions = { channel: "chrome", headless, args: headless ? ["--enable-unsafe-webgpu"] : [] };

  try {
    await server.listen();
    const browser = await chromium.launch(launchOptions);
    try {
      const startedAt = new Date().toISOString();
      const page = await browser.newPage();
      const pageErrors = [];
      page.on("pageerror", (error) => pageErrors.push(error.message));
      await page.goto(`http://${host}:${server.config.server.port}/tests/benchmarks/forecast/harness.html`);
      try {
        await page.waitForFunction(() => typeof window.runForecastBenchmark === "function", undefined, { timeout: 10_000 });
      } catch (error) {
        if (pageErrors.length) throw new Error(pageErrors.join("\n"), { cause: error });
        throw error;
      }

      const results = await page.evaluate((input) => window.runForecastBenchmark(input), options);
      if (pageErrors.length) throw new Error(pageErrors.join("\n"));
      const finishedSource = revision();
      if (source.sourceSha256 !== finishedSource.sourceSha256 || source.commit !== finishedSource.commit) {
        throw new Error("Forecast benchmark source changed during the run. Rerun from a fixed revision.");
      }

      const require = createRequire(import.meta.url);
      const report = {
        schemaVersion: 1,
        startedAt,
        finishedAt: new Date().toISOString(),
        source,
        host: { platform: platform(), release: release(), arch: arch(), cpu: cpus()[0]?.model, node: process.version },
        browser: {
          version: browser.version(),
          playwrightVersion: require("@playwright/test/package.json").version,
          launchOptions,
        },
        ...results,
      };
      await saveReport(output, report);
      printReport(report, output);
    } finally {
      await browser.close();
    }
  } finally {
    await server.close();
  }
}
