import type { CityConfig } from "./city/types";
import { Camera } from "./camera";
import shader from "./plane.wgsl?raw";

import { generateCity } from "./city/generateCity";
import { generateBuildings } from "./city/generateBuildings";
import { buildSignalCorridor, cityForecastJunctionIds, CORRIDOR_JUNCTION_IDS, hotspotRoadId } from "./trafficForecast/corridor";
import { createEvaluationLayout, createEvaluationPopulation, evaluationCityConfig,
  EVALUATION_BUS_FRACTION, EVALUATION_SCENARIOS } from "./trafficForecast/evaluation";
import { buildCityVertices } from "./city/buildCityVertices";
import { createEnvironment, environmentShader } from "./graphics/environment";
import { compileShader } from "./graphics/gpuShader";
import { createBuildingRenderer } from "./graphics/buildingRenderer";
import { createVehicleRenderer } from "./graphics/vehicleRenderer";
import { createTrafficSignalRenderer } from "./graphics/trafficSignalRenderer";
import { createVehicleSystem } from "./vehicles/vehicleSystem";
import type { IntersectionScheduler } from "./vehicles/reservations";

import { buildMovementMaskData } from "./vehicles/movementMasks";
import { buildVehicleRoadData } from "./vehicles/roadAdapter";

const canvas = document.querySelector<HTMLCanvasElement>("#scene")!;
const status = document.querySelector<HTMLParagraphElement>("#status")!;
const controls = document.querySelector<HTMLFormElement>("#vehicle-controls")!;
const countInput = document.querySelector<HTMLInputElement>("#vehicle-count")!;
const busInput = document.querySelector<HTMLInputElement>("#bus-percent")!;
const seedInput = document.querySelector<HTMLInputElement>("#population-seed")!;
const resetButton = document.querySelector<HTMLButtonElement>("#reset")!;
const pauseButton = document.querySelector<HTMLButtonElement>("#pause")!;
const population = document.querySelector<HTMLParagraphElement>("#population")!;
const clock = document.querySelector<HTMLParagraphElement>("#simulation-clock")!;
const fps = document.querySelector<HTMLParagraphElement>("#fps-counter")!;
let startupDevice: GPUDevice | undefined;

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter)
    throw new Error(
      "WebGPU is unavailable. Open this page in a WebGPU-enabled browser.",
    );

  const query = new URLSearchParams(location.search);
  const profileScheduler = query.get("profile") === "1" && adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: profileScheduler ? ["timestamp-query"] : [] });
  startupDevice = device;
  const canvasContext = canvas.getContext("webgpu");
  if (!canvasContext) throw new Error("This browser could not create a WebGPU canvas.");
  const context: GPUCanvasContext = canvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  const layoutVariation = query.get("layoutVariation");
  const topology = query.get("topology");
  const evaluation = EVALUATION_SCENARIOS.find(scenario => scenario === query.get("evaluation"));
  if (query.has("evaluation") && !evaluation) throw new RangeError("Unknown traffic evaluation scenario.");
  const corridor = !evaluation && topology === "corridor";
  const hotspot = !evaluation && topology === "grid" && query.get("scenario") === "hotspot";
  const predictiveSignals = (evaluation || corridor || topology === "grid") && query.get("forecast") === "1";
  const neighborhoodGrid = !evaluation && topology === "grid" && (hotspot || query.has("forecast"));

  const blocks = Number(query.get("blocks") ?? (neighborhoodGrid ? 8 : 64));
  const config: CityConfig = evaluation ? evaluationCityConfig(topology === "district" ? "district" : "grid") : {
    blocksX: corridor ? 3 : blocks,
    blocksZ: corridor ? 2 : blocks,
    blockSpacing: 65,
    topology: topology === "grid" ? "grid" : "district",
    layoutVariation: layoutVariation === null ? undefined : Number(layoutVariation),
    laneWidth: 3.5,
    buildingDensity: 0.75,
    seed: Number(query.get("seed") ?? 12345),
  };

  const corridorGraph = corridor ? buildSignalCorridor(config.blockSpacing, config.laneWidth) : undefined;
  const city = corridorGraph ? { roadGraph: corridorGraph, buildings: generateBuildings(config, corridorGraph) } 
    : generateCity(config);
  const graph = city.roadGraph;
  const evaluationLayout = evaluation ? createEvaluationLayout(graph, config) : undefined;
  const neighborhood = neighborhoodGrid ? cityForecastJunctionIds(graph, blocks, blocks) : undefined;
  const controlledJunctionIds = corridor ? CORRIDOR_JUNCTION_IDS : undefined;
  const predictiveNeighborhoods: (readonly number[])[] = [];
  if (predictiveSignals) {
    if (evaluationLayout) {
      const coverage = Number(query.get("neighborhoods") ?? 8);
      if (![2, 8, 16].includes(coverage) || coverage > evaluationLayout.neighborhoods.length) {
        throw new RangeError("Choose 2 or 8 neighborhoods, or 16 on the regular grid.");
      }
      predictiveNeighborhoods.push(...evaluationLayout.neighborhoods.slice(0, coverage));
    } else if (corridor) predictiveNeighborhoods.push(CORRIDOR_JUNCTION_IDS);
    else if (neighborhood) {
      predictiveNeighborhoods.push(neighborhood);
      if (query.get("neighborhoods") !== "1") {
        predictiveNeighborhoods.push(cityForecastJunctionIds(graph, blocks, blocks, -1));
      }
    }
  }
  const preloadQueueRoadId = hotspot && neighborhood ? hotspotRoadId(graph, neighborhood) : undefined;
  const buildings = city.buildings;
  const positions = new Float32Array(buildCityVertices(graph, config));

  const vertices = device.createBuffer({
    size: positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertices, 0, positions);

  const cameraBuffer = device.createBuffer({
    size: 16 * Float32Array.BYTES_PER_ELEMENT,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const environment = await createEnvironment(device, format, config.blocksX * config.blockSpacing, config.blocksZ * config.blockSpacing);
  const buildingsRenderer = await createBuildingRenderer(
    device,
    format,
    cameraBuffer,
    buildings,
    environment,
    config.blocksX * config.blockSpacing,
    config.blocksZ * config.blockSpacing,
    config.seed,
  );

  const initialOptions = evaluation
    ? { count: 0, seed: Number(query.get("seed") ?? 42), busFraction: EVALUATION_BUS_FRACTION }
    : { count: Number(query.get("vehicles") ?? (corridor ? 30 : neighborhoodGrid ? 160 : 2000)),
      seed: Number(query.get("seed") ?? 12345), busFraction: Number(query.get("buses") ?? 10) / 100 };
  countInput.value = String(initialOptions.count);
  busInput.value = String(initialOptions.busFraction * 100);
  seedInput.value = String(initialOptions.seed);
  if (evaluation) {
    countInput.disabled = true;
    busInput.disabled = true;
  }
  const topologySelect = document.querySelector<HTMLSelectElement>("#topology")!;
  topologySelect.value = corridor ? "corridor" : config.topology!;
  const initialTopology = topologySelect.value;
  const stepButton = document.querySelector<HTMLButtonElement>("#step")!;
  const scheduler: IntersectionScheduler = query.get("scheduler") === "legacy" ? "legacy"
    : query.get("scheduler") === "per-zone" ? "per-zone" : "bitmask";
  const schedulerSelect = document.querySelector<HTMLSelectElement>("#scheduler")!;
  schedulerSelect.value = scheduler;
  const schedulerInfo = document.querySelector<HTMLParagraphElement>("#scheduler-info")!;

  const useConflictZones = scheduler !== "legacy" && query.get("conflictZones") === "1";

  const maskTables = useConflictZones ? buildMovementMaskData(graph, buildVehicleRoadData(graph, config.laneWidth)) : undefined;

  // triple === always fries me
  schedulerInfo.textContent = scheduler === "legacy" ? "Scheduler: single owner (baseline)" 
                                        : `Scheduler: ${scheduler} · ${maskTables ? "progressive conflict zones" : "whole-junction fallback"}`;


  if (predictiveSignals) {
    schedulerInfo.textContent += corridor ? " · Predictive signals" : " · Downtown predictive signals";
    if (predictiveNeighborhoods.length > 1) schedulerInfo.textContent += ` · ${predictiveNeighborhoods.length} neighborhoods`;
  }
  if (hotspot || evaluation === "hotspot") schedulerInfo.textContent += " · Preloaded hotspot";
  const timingInfo = document.querySelector<HTMLParagraphElement>("#scheduler-timing")!;
  if (query.get("profile") === "1") {
    timingInfo.textContent = profileScheduler
      ? "Scheduler GPU: measuring…"
      : "GPU timestamps unavailable";
  }

  const vehicles = await createVehicleSystem(
    device, graph, config.laneWidth, initialOptions,
    { scheduler, profileScheduler, maskTables, controlledJunctionIds, predictiveNeighborhoods, preloadQueueRoadId },
  );
  let timingReadPending = false;


  // view in app
  const zoneParam = query.get("showZones");
  const zoneGrid = zoneParam === null ? undefined : vehicles.conflictGrids[Number(zoneParam)];

  const zoneOutput = zoneGrid ? document.createElement("pre") : undefined;
  if (zoneOutput) {
    schedulerInfo.after(zoneOutput);
  }

  let zoneReadPending = false;
  let lastZoneTime: number | undefined;

  const drawVehicles = await createVehicleRenderer(
    device,
    format,
    cameraBuffer,
    vehicles.renderBuffer,
    environment,
  );
  const signals = await createTrafficSignalRenderer(
    device, format, cameraBuffer, graph, config.laneWidth, vehicles.signalLookupBytes,
  );

  const module = await compileShader(device, "Lit city ground", environmentShader + shader);
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto",
    vertex: {
      module,
      entryPoint: "vs",
      buffers: [
        {
          arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
        },
      ],
    },
    fragment: { module, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "greater",
    },
  });
  const cameraBindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: environment.surfaceEntries(cameraBuffer),
  });
  const camera = new Camera(canvas, config.blocksX * config.blockSpacing, config.blocksZ * config.blockSpacing);

  let depthTexture: GPUTexture | undefined;
  let lastTime = performance.now();
  let animationFrame = 0;
  let stopped = false;
  let paused = false;
  let lastClockUpdate = -1;
  let disposed = false;
  let pendingStep = false;
  let fpsWindowStart: number | undefined;
  let fpsFrameCount = 0;
  let framesInFlight = 0;
  let shadowsInitialized = false;

  function resetFps() {
    fpsWindowStart = undefined;
    fpsFrameCount = 0;
    fps.textContent = "FPS: —";
  }
  document.addEventListener("visibilitychange", resetFps);

  function dispose() {
    if (disposed) return;
    disposed = true;
    stopped = true;
    cancelAnimationFrame(animationFrame);
    document.removeEventListener("visibilitychange", resetFps);
    resetFps();
    if (document.pointerLockElement === canvas) document.exitPointerLock();
    camera.destroy();
    buildingsRenderer.destroy();
    environment.destroy();
    vehicles.destroy();
    signals.destroy();
    depthTexture?.destroy();
    cameraBuffer.destroy();
    vertices.destroy();
    device.destroy();
  }

  function fail(reason: unknown) {
    if (stopped) return;
    dispose();
    resetButton.disabled = true;
    pauseButton.disabled = true;
    stepButton.disabled = true;
    status.dataset.error = "true";
    status.textContent = `Simulation stopped: ${reason instanceof Error ? reason.message : String(reason)} Reload to restart.`;
    console.error(reason);
  }

  device.addEventListener("uncapturederror", (event) => fail(event.error));
  void device.lost.then((info) => fail(`GPU device lost: ${info.message || info.reason}`));

  function resetPopulation(options: typeof initialOptions) {
    lastZoneTime = undefined
    const preload = evaluationLayout && evaluation
      ? createEvaluationPopulation(evaluationLayout, evaluation, options.seed) : undefined;
    if (preload) {
      vehicles.debugReset(preload.states);
      countInput.value = String(preload.states.length);
    }
    const result = preload ? {
      admitted: preload.states.length, requested: preload.states.length, buses: preload.buses,
      cars: preload.states.length - preload.buses,
    } : vehicles.reset(options);
    delete status.dataset.forecastTick;
    delete status.dataset.forecastLatencyMs;
    delete status.dataset.forecastNeighborhoods;
    pendingStep = false;
    vehicles.setPaused(paused);
    population.textContent = `Vehicles: ${result.admitted.toLocaleString()} / ${result.requested.toLocaleString()}\nCars: ${result.cars.toLocaleString()}\nBuses: ${result.buses.toLocaleString()}`;
    status.dataset.error = "false";
    status.textContent = result.admitted < result.requested
      ? `${(result.requested - result.admitted).toLocaleString()} vehicles did not fit. Reduce the requested population or bus share.`
      : "";
    lastTime = performance.now();
    lastClockUpdate = -1;
  }

  controls.addEventListener("submit", (event) => {
    event.preventDefault();
    if (stopped) return;
    const count = countInput.valueAsNumber;
    const busPercent = busInput.valueAsNumber;
    const seed = seedInput.valueAsNumber;
    if (!Number.isSafeInteger(count) || count < 0 || !Number.isInteger(busPercent)
      || busPercent < 0 || busPercent > 100 || !Number.isInteger(seed)
      || seed < 0 || seed > 0xffffffff) {
      status.dataset.error = "true";
      status.textContent = "Enter a nonnegative whole vehicle count, a bus percentage from 0 to 100, and a seed from 0 to 4294967295.";
      return;
    }
      
    const topologyChanged = topologySelect.value !== initialTopology;
    if (topologyChanged || schedulerSelect.value !== scheduler || (!evaluation && seed !== config.seed)) {
      if (topologyChanged) {
        query.delete("layoutVariation");
        if (evaluation && topologySelect.value === "corridor") query.delete("evaluation");
        else if (evaluation && topologySelect.value === "district" && query.get("neighborhoods") === "16") {
          query.set("neighborhoods", "8");
        }
      }
      query.set("scheduler", schedulerSelect.value);

      query.set("topology", topologySelect.value);
      query.set("vehicles", String(count));
      query.set("seed", String(seed));
      query.set("buses", String(busPercent));
      location.search = query.toString();
      return;
    }
    try {
      resetPopulation({ count, seed, busFraction: busPercent / 100 });
    } catch (error) {
      status.dataset.error = "true";
      status.textContent = error instanceof Error ? error.message : String(error);
    }
  });
  pauseButton.addEventListener("click", () => {
    if (stopped) return;
    paused = !paused;
    vehicles.setPaused(paused);
    pauseButton.textContent = paused ? "Resume" : "Pause";
    pauseButton.setAttribute("aria-pressed", String(paused));
    lastTime = performance.now();
    lastClockUpdate = -1;
  });

  stepButton.addEventListener("click", () => {
    if (stopped) return;
    paused = true;
    vehicles.setPaused(true);
    pauseButton.textContent = "Resume";
    pauseButton.setAttribute("aria-pressed", "true");
    pendingStep = true;
    lastClockUpdate = -1;
  });
  resetPopulation(initialOptions);
  resetButton.disabled = false;
  pauseButton.disabled = false;
  stepButton.disabled = false;

  function frame(now: number) {
    if (stopped) return;
    if (framesInFlight >= 2) {
      animationFrame = requestAnimationFrame(frame);
      return;
    }
    try {
      const scale = Math.min(
        devicePixelRatio,
        device.limits.maxTextureDimension2D /
          Math.max(canvas.clientWidth, canvas.clientHeight),
      );
      const width = Math.max(1, Math.round(canvas.clientWidth * scale));
      const height = Math.max(1, Math.round(canvas.clientHeight * scale));
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;

      if (
        !depthTexture ||
        depthTexture.width !== width ||
        depthTexture.height !== height
      ) {
        depthTexture?.destroy();
        depthTexture = device.createTexture({
          size: [width, height],
          format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }

      const frameDt = Math.max(0, (now - lastTime) / 1000);
      const dt = Math.min(frameDt, 0.05);
      lastTime = now;
      const viewProjection = camera.viewProjection(width / height, dt);
      device.queue.writeBuffer(cameraBuffer, 0, viewProjection);
      environment.update(viewProjection, camera.eyePosition, now / 1000, width, height);

      const encoder = device.createCommandEncoder();
      if (pendingStep) pendingStep = !vehicles.encodeStep(encoder);
      else vehicles.encodeFrame(encoder, frameDt);
      status.dataset.steps = String(Math.round(vehicles.simulationTime * 60));
      signals.update(vehicles.simulationTime, vehicles.signalStates);
      const clockStep = Math.floor(vehicles.simulationTime * 10);
      if (clockStep !== lastClockUpdate) {
        clock.textContent = `${paused ? "Paused" : "Simulation"}: ${vehicles.simulationTime.toFixed(1)} s`;
        lastClockUpdate = clockStep;
      }
      environment.encode(encoder);
      if (!shadowsInitialized) {
        const shadowPass = encoder.beginRenderPass({ label: "Sun shadows", colorAttachments: [],
          depthStencilAttachment: { view: environment.shadowView, depthClearValue: 1,
            depthLoadOp: "clear", depthStoreOp: "store" } });
        buildingsRenderer.drawShadow(shadowPass);
        shadowPass.end();
        shadowsInitialized = true;
      }
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: context.getCurrentTexture().createView(),
            clearValue: [0.54, 0.76, 0.94, 1],
            loadOp: "clear",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: depthTexture.createView(),
          depthClearValue: 0,
          depthLoadOp: "clear",
          depthStoreOp: "store",
        },
      });
      environment.draw(pass);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, cameraBindGroup);
      pass.setVertexBuffer(0, vertices);
      pass.draw(positions.length / 3);

      buildingsRenderer.draw(pass);
      drawVehicles(pass, vehicles.activeCount);
      signals.draw(pass);

      pass.end();
      device.queue.submit([encoder.finish()]);
      void vehicles.finishForecastDecision()?.then(decision => {
        if (decision && !stopped) {
          status.dataset.forecastTick = String(decision.tick);
          status.dataset.forecastNeighborhoods = String(decision.winners.length);
          status.dataset.forecastLatencyMs = String(vehicles.forecastLatencyMs);
        }
      }).catch(fail);
      framesInFlight++;
      void device.queue.onSubmittedWorkDone().then(() => { framesInFlight--; }).catch(error => { if (!stopped) fail(error); });


      if (paused && zoneGrid && zoneOutput && !zoneReadPending && lastZoneTime !== vehicles.simulationTime) {
        const junctionId = zoneGrid.junctionId;
        const output = zoneOutput;
        lastZoneTime = vehicles.simulationTime;
        zoneReadPending = true;

        // Build UI representatinon for junction 4 which is the center junction in
        // 2x2 block city
        void vehicles.debugReadback().then(snapshot => {
            if (stopped) return;
            const mask = snapshot.junctionReservations[junctionId].reservedMask;
            const rows = Array.from({ length: 4 }, (_, row) =>
              Array.from({ length: 4 }, (_, column) =>
                (mask & (1 << (row * 4 + column))) !== 0 ? "■" : "·",
              ).join(" "),
            );
            output.textContent = [`Junction ${junctionId} · ■ reserved`, ...rows].join("\n");
          })
          .catch(error => { if (!stopped) fail(error); })
          .finally(() => { zoneReadPending = false; });
      }

      // Average rendered frame intervals over half a second, independently of
      // simulation time so the counter keeps updating while traffic is paused.
      if (fpsWindowStart === undefined) {
        fpsWindowStart = now;
      } else {
        fpsFrameCount++;
        const elapsed = now - fpsWindowStart;
        if (elapsed >= 500) {
          fps.textContent = `FPS: ${Math.round(fpsFrameCount * 1000 / elapsed)}`;
          fpsWindowStart = now;
          fpsFrameCount = 0;
          if (profileScheduler && !timingReadPending) {
            timingReadPending = true;
            void vehicles.readSchedulerTimings().then(times => {
              if (!stopped && times.length) timingInfo.textContent = `Scheduler GPU: ${(times.reduce((a, b) => a + b, 0) / times.length).toFixed(3)} ms/step`;
            }).catch(error => { if (!stopped) fail(error); }).finally(() => { timingReadPending = false; });
          }
        }
      }
      animationFrame = requestAnimationFrame(frame);
    } catch (error) {
      fail(error);
    }
  }
  animationFrame = requestAnimationFrame(frame);
  window.addEventListener("pagehide", dispose, { once: true });
}

main().catch((error: Error) => {
  startupDevice?.destroy();
  status.textContent = error.message;
  status.dataset.error = "true";
  console.error(error);
});
