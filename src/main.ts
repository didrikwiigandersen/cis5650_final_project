import type { CityConfig, ParkGround, Vec2 } from "./city/types";
import { Camera } from "./camera";
import shader from "./plane.wgsl?raw";

import { buildRoadGraph } from "./city/buildRoadGraph";
import { generateCity } from "./city/generateCity";
import { samplePath } from "./city/geometry";
import { generateBuildings } from "./city/generateBuildings";
import { generateImportedBuildings } from "./city/generateImportedBuildings";
import { buildSignalCorridor, cityForecastJunctionIds, CORRIDOR_JUNCTION_IDS, hotspotRoadId, localForecastJunctionGroups } from "./trafficForecast/corridor";
import {
  createEvaluationLayout, createEvaluationPopulation, evaluationCityConfig,
  EVALUATION_BUS_FRACTION, EVALUATION_SCENARIOS
} from "./trafficForecast/evaluation";
import { buildCityVertices } from "./city/buildCityVertices";
import { createEnvironment, environmentShader } from "./graphics/environment";
import { compileShader } from "./graphics/gpuShader";
import { createBuildingRenderer } from "./graphics/buildingRenderer";
import { createVehicleRenderer } from "./graphics/vehicleRenderer";
import { createNightRenderer, type LightingPreset } from "./graphics/nightRenderer";
import { createStreetScene } from "./graphics/streetScene";
import { surfaceShader, surfaceTargets } from "./graphics/gbuffer";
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
const NYC_DEFAULT_VEHICLES = { nyc: 60, "nyc-central-park": 1200 };

function isNYCMap(topology: string | null): topology is keyof typeof NYC_DEFAULT_VEHICLES {
  return topology === "nyc" || topology === "nyc-central-park";
}

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter)
    throw new Error(
      "WebGPU is unavailable. Open this page in a WebGPU-enabled browser.",
    );

  const query = new URLSearchParams(location.search);
  const profileScheduler = query.get("profile") === "1" && adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [] });
  startupDevice = device;
  const canvasContext = canvas.getContext("webgpu");
  if (!canvasContext) throw new Error("This browser could not create a WebGPU canvas.");
  const context: GPUCanvasContext = canvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  const layoutVariation = query.get("layoutVariation");
  const topology = query.get("topology");
  const nyc = isNYCMap(topology);
  const centralPark = topology === "nyc-central-park";
  const supportsEvaluation = !nyc || centralPark;
  const evaluation = supportsEvaluation ? EVALUATION_SCENARIOS.find(scenario => scenario === query.get("evaluation")) : undefined;
  if (supportsEvaluation && query.has("evaluation") && !evaluation) throw new RangeError("Unknown traffic evaluation scenario.");
  const corridor = !evaluation && topology === "corridor";
  const hotspot = !evaluation && topology === "grid" && query.get("scenario") === "hotspot";
  const predictiveSignals = query.get("forecast") !== "0";
  const neighborhoodGrid = !evaluation && topology === "grid" && (hotspot || predictiveSignals || query.has("forecast"));

  const nycNetwork = centralPark ? (await import("../road_data/nyc_central_park.network.json")).default
    : nyc ? (await import("../road_data/nyc_upper_east_side.network.json")).default : undefined;
  const nycGraph = nycNetwork ? buildRoadGraph({
    laneWidth: nycNetwork.laneWidth,
    nodes: nycNetwork.nodes.map(({ position: [x, z] }) => ({ position: [x, z] })),
    streets: nycNetwork.streets.map(({ centerline, ...street }) => ({
      ...street,
      centerline: centerline.map<Vec2>(([x, z]) => [x, z]),
    })),
  }) : undefined;
  const park: ParkGround | undefined = nycNetwork && "park" in nycNetwork ? {
    outline: nycNetwork.park.outline.map<Vec2>(([x, z]) => [x, z]),
    triangles: nycNetwork.park.triangles,
  } : undefined;
  const nycPoints = nycGraph && [...nycGraph.streets.flatMap(street => street.centerline), ...(park?.outline ?? [])];
  const nycBounds = nycPoints && {
    minX: Math.min(...nycPoints.map(([x]) => x)),
    minZ: Math.min(...nycPoints.map(([, z]) => z)),
    maxX: Math.max(...nycPoints.map(([x]) => x)),
    maxZ: Math.max(...nycPoints.map(([, z]) => z)),
  };
  const blocks = Number(query.get("blocks") ?? (neighborhoodGrid ? 8 : 16));
  const blockSpacing = 65;
  const config: CityConfig = evaluation && !nyc ? evaluationCityConfig(topology === "district" ? "district" : "grid") : {
    blocksX: nycBounds ? Math.ceil(nycBounds.maxX / blockSpacing) : corridor ? 3 : blocks,
    blocksZ: nycBounds ? Math.ceil(nycBounds.maxZ / blockSpacing) : corridor ? 2 : blocks,
    blockSpacing,
    topology: topology === "grid" ? "grid" : "district",
    layoutVariation: layoutVariation === null ? undefined : Number(layoutVariation),
    laneWidth: nycNetwork?.laneWidth ?? 3.5,
    buildingDensity: 0.75,
    seed: Number(query.get("seed") ?? 12345),
  };

  const corridorGraph = corridor ? buildSignalCorridor(config.blockSpacing, config.laneWidth) : undefined;
  const city = nycGraph ? { roadGraph: nycGraph, buildings: generateImportedBuildings(config, nycGraph, park?.outline) }
    : corridorGraph ? { roadGraph: corridorGraph, buildings: generateBuildings(config, corridorGraph) } : generateCity(config);
  const graph = city.roadGraph;
  const evaluationLayout = evaluation || (centralPark && predictiveSignals) ? createEvaluationLayout(graph, config) : undefined;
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
    } else {
      predictiveNeighborhoods.push(...localForecastJunctionGroups(graph));
    }
  }
  const preloadQueueRoadId = hotspot && neighborhood ? hotspotRoadId(graph, neighborhood) : undefined;
  const buildings = city.buildings;
  const vehicleRoads = buildVehicleRoadData(graph, config.laneWidth);
  const roadAttributes: number[] = [];
  const positions = new Float32Array(buildCityVertices(graph, config, roadAttributes, park));
  const roadCoordinates = device.createBuffer({ label: "Road surface coordinates", size: Math.max(16, roadAttributes.length * 4), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(roadCoordinates, 0, new Float32Array(roadAttributes));

  const vertices = device.createBuffer({
    size: positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertices, 0, positions);

  const cameraBuffer = device.createBuffer({
    size: 32 * Float32Array.BYTES_PER_ELEMENT,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const environment = await createEnvironment(device, format, config.blocksX * config.blockSpacing, config.blocksZ * config.blockSpacing, vehicleRoads.guardDistance);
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
    : {
      count: Number(query.get("vehicles") ?? (nyc ? NYC_DEFAULT_VEHICLES[topology] : corridor ? 30 : neighborhoodGrid ? 160 : 2000)),
      seed: Number(query.get("seed") ?? 12345), busFraction: Number(query.get("buses") ?? 10) / 100
    };
  countInput.value = String(initialOptions.count);
  busInput.value = String(initialOptions.busFraction * 100);
  seedInput.value = String(initialOptions.seed);
  if (evaluation) {
    countInput.disabled = true;
    busInput.disabled = true;
  }
  const topologySelect = document.querySelector<HTMLSelectElement>("#topology")!;
  topologySelect.value = nyc ? topology : corridor ? "corridor" : config.topology!;
  document.querySelector<HTMLElement>("#map-attribution")!.hidden = !nyc;
  const initialTopology = topologySelect.value;
  const predictiveInput = document.querySelector<HTMLInputElement>("#predictive-signals")!;
  predictiveInput.checked = predictiveSignals;
  const stepButton = document.querySelector<HTMLButtonElement>("#step")!;
  const scheduler: IntersectionScheduler = query.get("scheduler") === "legacy" ? "legacy"
    : query.get("scheduler") === "per-zone" ? "per-zone" : "bitmask";
  const schedulerSelect = document.querySelector<HTMLSelectElement>("#scheduler")!;
  schedulerSelect.value = scheduler;
  const schedulerInfo = document.querySelector<HTMLParagraphElement>("#scheduler-info")!;

  const useConflictZones = scheduler !== "legacy" && query.get("conflictZones") !== "0";

  const maskTables = useConflictZones ? buildMovementMaskData(graph, vehicleRoads) : undefined;

  schedulerInfo.textContent = scheduler === "legacy" ? "Scheduler: single owner (baseline)"
    : `Scheduler: ${scheduler} · ${maskTables ? "progressive conflict zones" : "whole-junction fallback"}`;

  if (predictiveSignals) {
    schedulerInfo.textContent += corridor || centralPark ? " · Predictive signals" : " · Downtown predictive signals";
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
    { scheduler, profileScheduler, maskTables, controlledJunctionIds: predictiveSignals ? controlledJunctionIds : undefined,
      predictiveNeighborhoods, preloadQueueRoadId },
  );
  let timingReadPending = false;

  const zoneParam = query.get("showZones");
  const zoneGrid = zoneParam === null ? undefined : vehicles.conflictGrids[Number(zoneParam)];

  const zoneOutput = zoneGrid ? document.createElement("pre") : undefined;
  if (zoneOutput) {
    schedulerInfo.after(zoneOutput);
  }

  let zoneReadPending = false;
  let lastZoneTime: number | undefined;

  const streets = await createStreetScene(device, cameraBuffer, graph);
  const night = await createNightRenderer(device, format, buildingsRenderer, streets, vehicles.renderBuffer,
    [config.blocksX * config.blockSpacing, config.blocksZ * config.blockSpacing], vehicles.activeCount);

  const drawVehicles = await createVehicleRenderer(
    device,
    format,
    cameraBuffer,
    vehicles.renderBuffer,
    environment,
    night.previousPoses,
  );
  const signals = await createTrafficSignalRenderer(
    device, format, cameraBuffer, graph, config.laneWidth, vehicles.signalLookupBytes,
  );

  const module = await compileShader(device, "Lit city ground", environmentShader + surfaceShader + shader);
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
        { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }] },
      ],
    },
    fragment: { module, entryPoint: "fs", targets: surfaceTargets },
    primitive: { topology: "triangle-list" },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "greater",
    },
  });
  const cameraBindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cameraBuffer } }, { binding: 1, resource: { buffer: environment.buffer } }],
  });
  const { minX, minZ, maxX, maxZ } = nycBounds ?? {
    minX: 0, minZ: 0, maxX: config.blocksX * config.blockSpacing, maxZ: config.blocksZ * config.blockSpacing,
  };
  const camera = new Camera(canvas, maxX - minX, maxZ - minZ);

  const previousViewProjection = new Float32Array(16);
  let cameraInitialized = false;
  let lastTime = performance.now();
  let animationFrame = 0;
  let stopped = false;
  let paused = query.get("paused") === "1";
  let lastClockUpdate = -1;
  let disposed = false;
  let pendingStep = false;
  let fpsWindowStart: number | undefined;
  let fpsFrameCount = 0;
  let framesInFlight = 0;
  const lightingPreset = document.querySelector<HTMLSelectElement>("#lighting-preset")!;
  const lightingMode = document.querySelector<HTMLSelectElement>("#lighting-mode")!;
  const lightSamples = document.querySelector<HTMLSelectElement>("#light-samples")!;
  const lightingQuality = document.querySelector<HTMLSelectElement>("#lighting-quality")!;
  const cameraPreset = document.querySelector<HTMLSelectElement>("#camera-preset")!;
  const denoise = document.querySelector<HTMLInputElement>("#denoise")!;
  const lightingInfo = document.querySelector<HTMLParagraphElement>("#lighting-timing")!;
  lightingPreset.value = query.get("lighting") === "day" ? "day"
    : query.get("lighting") === "night" ? "night" : "dusk";

  function configureLighting() {
    environment.setPreset(lightingPreset.value as LightingPreset);
    night.configure({
      preset: lightingPreset.value as LightingPreset,
      mode: lightingMode.value === "ris" ? "ris" : lightingMode.value === "temporal" ? "temporal" : "restir",
      candidates: Number(lightSamples.value),
      scale: Number(lightingQuality.value),
      denoise: denoise.checked,
    });
  }
  for (const control of [lightingPreset, lightingMode, lightSamples, lightingQuality, denoise]) {
    control.addEventListener("change", configureLighting);
  }
  configureLighting();

  const centerX = (minX + maxX) / 2;
  const centerZ = (minZ + maxZ) / 2;
  const centerJunction = graph.intersections.reduce((best, node) =>
    Math.hypot(node.position[0] - centerX, node.position[1] - centerZ)
      < Math.hypot(best.position[0] - centerX, best.position[1] - centerZ) ? node : best);
  function setCamera() {
    const [x, z] = centerJunction.position;
    const approach = graph.segments.find(segment => segment.toNodeId === centerJunction.id);
    const sample = approach ? samplePath(approach.path,
      Math.max(0, approach.length - (cameraPreset.value === "street" ? 28 : 52))) : undefined;
    const px = sample?.position[0] ?? x + 18;
    const pz = sample?.position[1] ?? z + 24;
    if (cameraPreset.value === "street") camera.lookAt([px, 7, pz], [x, 2, z]);
    else if (cameraPreset.value === "intersection") camera.lookAt([px, 38, pz], [x, 3, z]);
    else {
      const extent = Math.max(maxX - minX, maxZ - minZ);
      const height = centralPark ? extent * 1.1 : extent * 0.4;
      const offset = centralPark ? extent * 0.2 : extent;
      camera.lookAt([centerX, height, centerZ + offset], [centerX, 0, centerZ]);
    }
    night.invalidate();
    cameraInitialized = false;
  }
  cameraPreset.addEventListener("change", setCamera);
  const view = query.get("camera");
  cameraPreset.value = view === "overview" || view === "street" || view === "intersection"
    ? view : nyc ? "overview" : "intersection";
  setCamera();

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
    night.destroy();
    streets.destroy();
    roadCoordinates.destroy();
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

  function installPopulation(options: typeof initialOptions) {
    const preload = evaluationLayout && evaluation
      ? createEvaluationPopulation(evaluationLayout, evaluation, options.seed) : undefined;
    if (!preload) return vehicles.reset(options);
    vehicles.debugReset(preload.states);
    countInput.value = String(preload.states.length);
    return {
      admitted: preload.states.length, requested: preload.states.length,
      buses: preload.buses, cars: preload.states.length - preload.buses,
    };
  }

  let populationOptions = initialOptions;
  async function resetPopulation(options: typeof initialOptions) {
    resetButton.disabled = true;
    const previousOptions = populationOptions;
    try {
      lastZoneTime = undefined;
      const result = installPopulation(options);
      delete status.dataset.forecastTick;
      delete status.dataset.forecastLatencyMs;
      delete status.dataset.forecastNeighborhoods;
      night.invalidate();
      pendingStep = false;
      vehicles.setPaused(paused);
      population.textContent = `Vehicles: ${result.admitted.toLocaleString()} / ${result.requested.toLocaleString()}\nCars: ${result.cars.toLocaleString()}\nBuses: ${result.buses.toLocaleString()}`;
      status.dataset.error = "false";
      status.textContent = result.admitted < result.requested
        ? `${(result.requested - result.admitted).toLocaleString()} vehicles did not fit. Reduce the requested population or bus share.`
        : "";
      clock.textContent = `${paused ? "Paused" : "Simulation"}: 0.0 s`;
      await night.reservePopulation(Math.max(1, result.admitted));
      populationOptions = options;
      lastTime = performance.now();
      lastClockUpdate = -1;
    } catch (error) {
      const restored = installPopulation(previousOptions);
      population.textContent = `Vehicles: ${restored.admitted.toLocaleString()} / ${restored.requested.toLocaleString()}\nCars: ${restored.cars.toLocaleString()}\nBuses: ${restored.buses.toLocaleString()}`;
      night.invalidate();
      throw error;
    } finally {
      resetButton.disabled = stopped;
    }
  }

  topologySelect.addEventListener("change", () => controls.requestSubmit());
  predictiveInput.addEventListener("change", () => controls.requestSubmit());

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

    const nextTopology = topologySelect.value;
    const topologyChanged = nextTopology !== initialTopology;
    const forecastChanged = predictiveInput.checked !== predictiveSignals;
    const enteringNYC = topologyChanged && isNYCMap(nextTopology);
    if (topologyChanged || forecastChanged || schedulerSelect.value !== scheduler || (!evaluation && seed !== config.seed)) {
      query.set("forecast", predictiveInput.checked ? "1" : "0");
      if (forecastChanged && !topologyChanged && topology === "grid" && !evaluation) {
        query.set("blocks", String(blocks));
      }
      if (topologyChanged) {
        query.delete("layoutVariation");
        if (enteringNYC || nextTopology === "corridor") query.delete("evaluation");
        else if (evaluation && nextTopology === "district" && query.get("neighborhoods") === "16") {
          query.set("neighborhoods", "8");
        }
      }
      query.set("paused", paused ? "1" : "0");
      query.set("lighting", lightingPreset.value);
      query.set("camera", enteringNYC ? "overview" : cameraPreset.value);
      query.set("scheduler", schedulerSelect.value);

      query.set("topology", nextTopology);
      query.set("vehicles", String(enteringNYC && (evaluation || count === populationOptions.count)
        ? NYC_DEFAULT_VEHICLES[nextTopology] : count));
      query.set("seed", String(seed));
      query.set("buses", String(busPercent));
      location.search = query.toString();
      return;
    }
    try {
      void resetPopulation({ count, seed, busFraction: busPercent / 100 }).catch(error => { status.dataset.error = "true"; status.textContent = String(error); });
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
    clock.textContent = `${paused ? "Paused" : "Simulation"}: ${vehicles.simulationTime.toFixed(1)} s`;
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
  pauseButton.textContent = paused ? "Resume" : "Pause";
  pauseButton.setAttribute("aria-pressed", String(paused));
  await resetPopulation(initialOptions);
  resetButton.disabled = false;
  pauseButton.disabled = false;
  stepButton.disabled = false;

  function frame(now: number) {
    if (stopped) return;
    if (framesInFlight >= 2 || !night.ready) {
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

      const frameDt = Math.max(0, (now - lastTime) / 1000);
      const dt = Math.min(frameDt, 0.05);
      lastTime = now;
      const viewProjection = camera.viewProjection(width / height, dt);
      if (!cameraInitialized) { previousViewProjection.set(viewProjection); cameraInitialized = true; }
      device.queue.writeBuffer(cameraBuffer, 0, viewProjection);
      device.queue.writeBuffer(cameraBuffer, 64, previousViewProjection);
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
      const geometry = night.prepare(width, height, viewProjection, previousViewProjection, camera.eyePosition, vehicles.activeCount);
      const pass = encoder.beginRenderPass({ label: "Deferred city surfaces", ...geometry });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, cameraBindGroup);
      pass.setVertexBuffer(0, vertices);
      pass.setVertexBuffer(1, roadCoordinates);
      pass.draw(positions.length / 3);

      buildingsRenderer.draw(pass);
      drawVehicles(pass, vehicles.activeCount);
      signals.draw(pass);
      streets.draw(pass);

      pass.end();
      night.encode(encoder, context.getCurrentTexture().createView(), environment.skyView, vehicles.activeCount, Math.round(vehicles.simulationTime * 60));
      previousViewProjection.set(viewProjection);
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

        // Display reservations for the selected junction's conflict grid.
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
          const [renderWidth, renderHeight] = night.resolution;
          const [nativeWidth, nativeHeight] = night.nativeResolution;
          lightingInfo.textContent = night.timings.length ? `Shadow shading GPU: ${night.timings[2].toFixed(1)} ms · lights ${renderWidth}×${renderHeight}` : `Lighting: ${renderWidth}×${renderHeight}`;
          lightingInfo.textContent += ` · image ${nativeWidth}×${nativeHeight}`;
          lightingInfo.title = night.timings.map((time, i) => `${["Vehicle geometry emission", "RIS and temporal reuse", "Visibility and shading", "Temporal reconstruction"][i]}: ${time.toFixed(2)} ms`).join("\n");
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
