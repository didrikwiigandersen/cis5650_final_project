import { compileShader } from "../../../src/graphics/gpuShader";
import { createForecastFixture } from "../../../src/trafficForecast/fixtures";
import { createForecastEngine } from "../../../src/trafficForecast/gpu";
import { compileForecastPlans, FORECAST_STEPS } from "../../../src/trafficForecast/phase";
import { evaluateForecastReference } from "../../../src/trafficForecast/reference";

type FixtureName = Parameters<typeof createForecastFixture>[0];
type Fixture = ReturnType<typeof createForecastFixture>;
type ForecastEngine = Awaited<ReturnType<typeof createForecastEngine>>;
type ForecastMode = Parameters<ForecastEngine["encode"]>[1];
type Reference = ReturnType<typeof evaluateForecastReference>;

const MODES = ["baseline", "fused"] as const satisfies readonly ForecastMode[];
const BENCHMARK_FIXTURES = ["open", "full", "scale"] as const satisfies readonly FixtureName[];
const WINNER_WORDS = 4;
const WINNER_BYTES = WINNER_WORDS * Uint32Array.BYTES_PER_ELEMENT;
const TIMESTAMP_BYTES = 2 * BigUint64Array.BYTES_PER_ELEMENT;
const CONSUMER_XOR = 0x5a5a5a5a;

interface BenchmarkOptions {
  readonly warmups: number;
  readonly samples: number;
  readonly timestamps: boolean;
}

function assertWords(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string): void {
  if (actual.length !== expected.length || Array.from(actual).some((value, i) => value !== expected[i])) {
    throw new Error(`${label}: received [${Array.from(actual)}], expected [${Array.from(expected)}].`);
  }
}

function winnerRecord(reference: Reference): number[] {
  return [reference.candidateIndex, reference.actions[0] ?? 0, reference.actions[1] ?? 0, reference.actions[2] ?? 0];
}

function assertScores(actual: readonly number[], reference: Reference, label: string): void {
  if (actual.length !== reference.scores.length) {
    throw new Error(`${label}: expected ${reference.scores.length} scores, received ${actual.length}.`);
  }
  for (const [i, score] of actual.entries()) {
    const expected = reference.scores[i];
    const tolerance = 1e-4 + 1e-5 * Math.abs(expected);
    if (!Number.isFinite(score) || Math.abs(score - expected) > tolerance) {
      throw new Error(`${label}: candidate ${i} scored ${score}, expected ${expected} (tolerance ${tolerance}).`);
    }
  }
}

async function withGpu<T>(
  timestamps: boolean,
  run: (device: GPUDevice, metadata: object) => Promise<T>,
): Promise<T> {
  const powerPreference = "high-performance";
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference });
  if (!adapter) throw new Error("A WebGPU adapter is unavailable in this browser.");
  const { vendor, architecture, device: deviceName, description, isFallbackAdapter } = adapter.info;
  const adapterName = [vendor, architecture, deviceName, description].join(" ");
  if (isFallbackAdapter || /swiftshader|lavapipe|llvmpipe|software rasterizer/i.test(adapterName)) {
    throw new Error(`The forecast harness requires hardware WebGPU. Received ${adapterName.trim() || "a fallback adapter"}.`);
  }

  const availableFeatures = [...adapter.features].sort();
  const enableTimestamps = timestamps && adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: enableTimestamps ? ["timestamp-query"] : [] });
  const errors: string[] = [];
  const captureError = (event: GPUUncapturedErrorEvent) => errors.push(event.error.message);
  device.addEventListener("uncapturederror", captureError);
  const metadata = {
    vendor, architecture, device: deviceName, description, isFallbackAdapter, powerPreference,
    availableFeatures, deviceFeatures: [...device.features].sort(),
  };

  device.pushErrorScope("validation");
  try {
    const result = await run(device, metadata);
    const validationError = await device.popErrorScope();
    if (validationError) errors.push(validationError.message);
    if (errors.length) throw new Error(`WebGPU reported errors:\n${errors.join("\n")}`);
    return result;
  } finally {
    device.removeEventListener("uncapturederror", captureError);
    device.destroy();
  }
}

function prepareFixture(fixture: Fixture) {
  const plans = compileForecastPlans(fixture.states, fixture.timings);
  const reference = evaluateForecastReference(fixture.topology, fixture.counts, plans);
  const { expected } = fixture;
  if (expected) {
    assertWords(
      [reference.candidateIndex, ...reference.actions],
      [expected.candidateIndex, ...expected.actions],
      `${fixture.name} reference winner`,
    );
    if (reference.scores[reference.candidateIndex] !== expected.score) {
      throw new Error(`${fixture.name} reference winner score was ${reference.scores[reference.candidateIndex]}, expected ${expected.score}.`);
    }
  }
  return { fixture, plans, reference };
}

async function withFixture<T>(
  device: GPUDevice,
  fixtureName: FixtureName,
  run: (scenario: Awaited<ReturnType<typeof prepareGpuFixture>>) => Promise<T>,
): Promise<T> {
  const scenario = await prepareGpuFixture(device, fixtureName);
  try {
    return await run(scenario);
  } finally {
    scenario.destroy();
  }
}

async function prepareGpuFixture(device: GPUDevice, fixtureName: FixtureName) {
  const prepared = prepareFixture(createForecastFixture(fixtureName));
  const { fixture, plans } = prepared;
  const engine = await createForecastEngine(device, fixture.topology);
  const counts = device.createBuffer({
    label: "Forecast fixture counts",
    size: fixture.counts.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const planBuffer = device.createBuffer({
    label: "Forecast fixture plans",
    size: plans.words.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  return {
    ...prepared,
    engine,
    inputs: { counts, plans: planBuffer, candidateCount: plans.candidateCount },
    upload() {
      device.queue.writeBuffer(counts, 0, fixture.counts);
      device.queue.writeBuffer(planBuffer, 0, plans.words);
    },
    destroy() {
      counts.destroy();
      planBuffer.destroy();
      engine.destroy();
    },
  };
}

type GpuFixture = Awaited<ReturnType<typeof prepareGpuFixture>>;

function createReadback(device: GPUDevice, size: number): GPUBuffer {
  return device.createBuffer({
    label: "Forecast readback",
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
}

async function mapReadback<T>(staging: GPUBuffer, read: (bytes: ArrayBuffer) => T): Promise<T> {
  await staging.mapAsync(GPUMapMode.READ);
  try {
    return read(staging.getMappedRange());
  } finally {
    staging.unmap();
  }
}

async function createWinnerConsumer(device: GPUDevice, winnerBuffer: GPUBuffer) {
  const module = await compileShader(device, "Forecast winner consumer", `
    @group(0) @binding(0) var<storage, read> winner: array<u32, 4>;
    @group(0) @binding(1) var<storage, read_write> consumed: array<u32, 4>;

    @compute @workgroup_size(4)
    fn main(@builtin(local_invocation_index) index: u32) {
      consumed[index] = winner[index] ^ ${CONSUMER_XOR}u;
    }
  `);
  const pipeline = await device.createComputePipelineAsync({
    label: "Consume forecast winner",
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
  const output = device.createBuffer({
    label: "Consumed forecast winner",
    size: WINNER_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: winnerBuffer } },
      { binding: 1, resource: { buffer: output } },
    ],
  });
  return {
    output,
    encode(encoder: GPUCommandEncoder) {
      const pass = encoder.beginComputePass({ label: "Read forecast winner on the GPU" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
    },
  };
}

async function checkGpuFixture(device: GPUDevice, scenario: GpuFixture) {
  const { engine, inputs, plans, reference, fixture } = scenario;
  const expectedWinner = winnerRecord(reference);
  const scoreBytes = plans.candidateCount * Float32Array.BYTES_PER_ELEMENT;
  const consumer = await createWinnerConsumer(device, engine.winnerBuffer);
  const staging = createReadback(device, scoreBytes + 2 * WINNER_BYTES);
  const results = [];

  try {
    scenario.upload();
    for (const mode of MODES) {
      const encoder = device.createCommandEncoder();
      engine.encode(encoder, mode, inputs);
      consumer.encode(encoder);
      encoder.copyBufferToBuffer(engine.scoreBuffer, 0, staging, 0, scoreBytes);
      encoder.copyBufferToBuffer(engine.winnerBuffer, 0, staging, scoreBytes, WINNER_BYTES);
      encoder.copyBufferToBuffer(consumer.output, 0, staging, scoreBytes + WINNER_BYTES, WINNER_BYTES);
      device.queue.submit([encoder.finish()]);

      const result = await mapReadback(staging, (bytes) => ({
        mode,
        scores: Array.from(new Float32Array(bytes, 0, plans.candidateCount)),
        winner: Array.from(new Uint32Array(bytes, scoreBytes, WINNER_WORDS)),
        consumedWinner: Array.from(new Uint32Array(bytes, scoreBytes + WINNER_BYTES, WINNER_WORDS),
          (value) => (value ^ CONSUMER_XOR) >>> 0),
      }));
      const label = `${fixture.name} ${mode}`;
      assertScores(result.scores, reference, label);
      assertWords(result.winner, expectedWinner, `${label} winner`);
      assertWords(result.consumedWinner, expectedWinner, `${label} GPU-consumed winner`);
      results.push(result);
    }

    return {
      name: fixture.name,
      candidateCount: plans.candidateCount,
      junctionCount: plans.junctionCount,
      counts: Array.from(fixture.counts),
      winningDelays: plans.delays[reference.candidateIndex],
      reference: { scores: Array.from(reference.scores), winner: expectedWinner },
      results,
    };
  } finally {
    staging.destroy();
    consumer.output.destroy();
  }
}

async function runForecastCheck(fixtureName: FixtureName) {
  return withGpu(false, (device) => withFixture(device, fixtureName, (scenario) => checkGpuFixture(device, scenario)));
}

function summarize(samples: readonly number[]) {
  const ascending = [...samples].sort((first, second) => first - second);
  const middle = Math.floor(ascending.length / 2);
  const medianMs = ascending.length % 2 === 0
    ? (ascending[middle - 1] + ascending[middle]) / 2
    : ascending[middle];
  const p95Ms = ascending[Math.ceil(0.95 * ascending.length) - 1];
  const totalMs = samples.reduce((total, sample) => total + sample, 0);
  return { medianMs, p95Ms, totalMs, samplesMs: samples };
}

function createTimestampProbe(device: GPUDevice) {
  const querySet = device.createQuerySet({ type: "timestamp", count: 2 });
  const resolved = device.createBuffer({
    label: "Forecast timestamp resolve",
    size: TIMESTAMP_BYTES,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  return {
    writes: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    encode(encoder: GPUCommandEncoder, staging: GPUBuffer) {
      encoder.resolveQuerySet(querySet, 0, 2, resolved, 0);
      encoder.copyBufferToBuffer(resolved, 0, staging, WINNER_BYTES, TIMESTAMP_BYTES);
    },
    destroy() {
      resolved.destroy();
      querySet.destroy();
    },
  };
}

type TimestampProbe = ReturnType<typeof createTimestampProbe>;

async function measureDecision(
  device: GPUDevice,
  scenario: GpuFixture,
  mode: ForecastMode,
  staging: GPUBuffer,
  timestamps?: TimestampProbe,
) {
  const startedAt = performance.now();
  scenario.upload();
  const encoder = device.createCommandEncoder();
  scenario.engine.encode(encoder, mode, { ...scenario.inputs, timestampWrites: timestamps?.writes });
  encoder.copyBufferToBuffer(scenario.engine.winnerBuffer, 0, staging, 0, WINNER_BYTES);
  timestamps?.encode(encoder, staging);
  device.queue.submit([encoder.finish()]);
  const result = await mapReadback(staging, (bytes) => {
    const winner = Array.from(new Uint32Array(bytes, 0, WINNER_WORDS));
    if (!timestamps) return { winner };
    const values = new BigUint64Array(bytes, WINNER_BYTES, 2);
    return { winner, gpuMs: Number(values[1] - values[0]) / 1e6 };
  });
  const wallMs = performance.now() - startedAt;
  assertWords(result.winner, winnerRecord(scenario.reference), `${scenario.fixture.name} ${mode} benchmark winner`);
  return { wallMs, gpuMs: result.gpuMs };
}

const MEASUREMENT_ORDERS = [MODES, [MODES[1], MODES[0]]] as const;

async function collectSamples(
  device: GPUDevice,
  scenario: GpuFixture,
  staging: GPUBuffer,
  count: number,
  timestamps?: TimestampProbe,
) {
  const samples: Record<ForecastMode, number[]> = { baseline: [], fused: [] };
  for (let trial = 0; trial < count; trial++) {
    for (const mode of MEASUREMENT_ORDERS[trial % MEASUREMENT_ORDERS.length]) {
      const result = await measureDecision(device, scenario, mode, staging, timestamps);
      const sample = timestamps ? result.gpuMs : result.wallMs;
      if (sample === undefined || !Number.isFinite(sample) || sample < 0) {
        throw new Error(`Invalid ${timestamps ? "GPU timestamp" : "wall-clock"} sample: ${sample}.`);
      }
      samples[mode].push(sample);
    }
  }
  return samples;
}

async function benchmarkFixture(device: GPUDevice, scenario: GpuFixture, options: BenchmarkOptions) {
  const check = await checkGpuFixture(device, scenario);
  const probe = device.features.has("timestamp-query") ? createTimestampProbe(device) : undefined;
  const staging = createReadback(device, WINNER_BYTES + (probe ? TIMESTAMP_BYTES : 0));

  try {
    await collectSamples(device, scenario, staging, options.warmups);
    const wall = await collectSamples(device, scenario, staging, options.samples);
    const gpu = probe ? await collectSamples(device, scenario, staging, options.samples, probe) : undefined;
    const timings = MODES.map((mode) => {
      const wallSummary = summarize(wall[mode]);
      if (wallSummary.totalMs <= 0) throw new Error("The browser clock did not resolve the benchmark duration.");
      return {
        mode,
        wall: wallSummary,
        forecastsPerSecond: scenario.plans.candidateCount * options.samples * 1_000 / wallSummary.totalMs,
        gpu: gpu ? summarize(gpu[mode]) : null,
      };
    });

    return {
      ...check,
      cellCount: scenario.fixture.topology.cells.length,
      movementCount: scenario.fixture.topology.movements.length,
      timings,
    };
  } finally {
    staging.destroy();
    probe?.destroy();
  }
}

async function runForecastBenchmark(options: BenchmarkOptions) {
  return withGpu(options.timestamps, async (device, adapter) => {
    const scenarios = [];
    for (const fixtureName of BENCHMARK_FIXTURES) {
      scenarios.push(await withFixture(device, fixtureName, (scenario) => benchmarkFixture(device, scenario, options)));
    }
    return {
      adapter,
      browserUserAgent: navigator.userAgent,
      scenarios,
      methodology: {
        rendering: false,
        forecastSteps: FORECAST_STEPS,
        warmupsPerMode: options.warmups,
        samplesPerMode: options.samples,
        alternatingOrder: MEASUREMENT_ORDERS,
        wallInterval: "Begin upload of prepared counts and plans through command encoding, submission, and mapped winner decode.",
        throughput: "Completed candidate forecasts divided by the sum of that mode's end-to-end sample times.",
        gpuInterval: device.features.has("timestamp-query")
          ? "Compute pass timestamps from separate trials, excluding uploads, readback and host work."
          : null,
        gpuTimestampsUnavailableReason: device.features.has("timestamp-query")
          ? null
          : options.timestamps ? "The adapter does not support timestamp-query." : "Timestamp trials were disabled.",
        quantiles: "Median uses the mean of the middle pair at even sample counts. p95 uses nearest rank.",
      },
    };
  });
}

declare global {
  interface Window {
    runForecastCheck: typeof runForecastCheck;
    runForecastBenchmark: typeof runForecastBenchmark;
  }
}

window.runForecastCheck = runForecastCheck;
window.runForecastBenchmark = runForecastBenchmark;
