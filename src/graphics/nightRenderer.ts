import { mat4 } from "wgpu-matrix";
import { compileShader } from "./gpuShader";
import { createBvh, type Bvh } from "./bvh";
import { createRadixSort } from "./radixSort";
import types from "./lightingTypes.wgsl?raw";
import facade from "./facade.wgsl?raw";
import shapes from "./vehicleShape.wgsl?raw";
import streetShapes from "./streetShape.wgsl?raw";
import lightsCode from "./lights.wgsl?raw";
import restirCode from "./restir.wgsl?raw";
import visibilityCode from "./visibility.wgsl?raw";
import sceneCode from "./sceneGeometry.wgsl?raw";
import gatherCode from "./lightingGather.wgsl?raw";
import postCode from "./postprocess.wgsl?raw";
export type LightingPreset = "day" | "dusk" | "night";
export interface LightingSettings {
  preset: LightingPreset;
  mode: "restir" | "ris" | "temporal";
  scale: number;
  denoise: boolean;
  candidates: number;
  bloom: number;
}
const PRESETS = {
  day: { sun: [-0.55, 0.65, -0.45], sunColor: [1.65, 1.43, 1.15, 1], ambient: [0.18, 0.24, 0.31, 0.15], exposure: 0.85, fog: 0.000025 },
  dusk: { sun: [-0.85, 0.08, -0.45], sunColor: [1.0, 0.36, 0.16, 0.24], ambient: [0.035, 0.065, 0.13, 1], exposure: 1.35, fog: 0.000055 },
  night: { sun: [-0.55, 0.65, -0.45], sunColor: [0.3, 0.42, 0.8, 0.025], ambient: [0.008, 0.015, 0.035, 1], exposure: 1.65, fog: 0.00004 },
} as const;
export async function createNightRenderer(device: GPUDevice, format: GPUTextureFormat, buildings: {
  primitiveBuffer: GPUBuffer;
  primitiveCapacity: number;
  drawArguments: GPUBuffer;
}, streets: {
  fixtureBuffer: GPUBuffer;
  fixtureCount: number;
  walkBuffer: GPUBuffer;
  walkCount: number;
}, poses: GPUBuffer, extent: [number, number], initialCount: number) {
  const owned: GPUBuffer[] = [];
  function buffer(label: string, size: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) {
    const bytes = Math.max(32, Math.ceil(size / 4) * 4);
    if (bytes > device.limits.maxBufferSize || ((usage & GPUBufferUsage.STORAGE) && bytes > device.limits.maxStorageBufferBindingSize))
      throw new RangeError(`${label} exceeds this GPU's buffer limit.`);
    const result = device.createBuffer({ label, size: bytes, usage });
    owned.push(result);
    return result;
  }
  const uniform = buffer("Deferred lighting frame", 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const previousPoses = buffer("Previous frame vehicle poses", poses.size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const frameData = new ArrayBuffer(256), frameFloats = new Float32Array(frameData), frameInts = new Uint32Array(frameData);
  const staticCount = buildings.primitiveCapacity * 4 + streets.fixtureCount;
  const staticKeys = buffer("Static light cell keys", Math.max(1, staticCount) * 8);
  const cellSize = Math.max(48, Math.max(...extent) / 126);
  const gridWidth = Math.max(1, Math.ceil(extent[0] / cellSize) + 1), gridHeight = Math.max(1, Math.ceil(extent[1] / cellSize) + 1);
  const lightCounts = buffer("Moving light histogram", gridWidth * gridHeight * 4);
  const lightBlocks = buffer("Light cell scan totals", Math.ceil(gridWidth * gridHeight / 128) * 4);
  const lightBlockPrefixes = buffer("Light cell block prefixes", Math.ceil(gridWidth * gridHeight / 128) * 4);
  const cells = buffer("Light cell ranges", gridWidth * gridHeight * 16);
  const sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  const [lightModule, restirModule, visibilityModule, postModule, sceneModule, gatherModule] = await Promise.all([
    compileShader(device, "GPU light generation and spatial indexing", types + facade + shapes + streetShapes + lightsCode),
    compileShader(device, "Spatiotemporal reservoir resampling", types + facade + restirCode),
    compileShader(device, "BVH shadow rays and HDR lighting", types + facade + shapes + visibilityCode),
    compileShader(device, "Temporal reconstruction, atrous filtering and HDR composite", types + facade + postCode),
    compileShader(device, "Static scene shadow geometry", types + facade + shapes + streetShapes + sceneCode),
    compileShader(device, "Native surface footprint gathering", types + facade + gatherCode),
  ]);
  type BindingKind = "uniform" | "read" | "write" | "float" | "position" | "depth" | "sampler" | "output" | "positionOutput";
  function layout(spec: Record<number, BindingKind>, visibility = GPUShaderStage.COMPUTE) {
    return device.createBindGroupLayout({
      entries: Object.entries(spec).map(([key, kind]) => {
        const binding = Number(key);
        if (kind === "uniform" || kind === "read" || kind === "write") {
          return { binding, visibility, buffer: { type: kind === "uniform" ? "uniform" : kind === "read" ? "read-only-storage" : "storage" } };
        }
        if (kind === "output" || kind === "positionOutput")
          return { binding, visibility, storageTexture: { access: "write-only", format: kind === "positionOutput" ? "rgba32float" : "rgba16float" } };
        if (kind === "sampler")
          return { binding, visibility, sampler: { type: "filtering" } };
        return { binding, visibility, texture: { sampleType: kind === "position" ? "unfilterable-float" : kind === "depth" ? "depth" : "float" } };
      }) as GPUBindGroupLayoutEntry[]
    });
  }
  const layouts: Record<string, Record<number, BindingKind>> = {
    gather: { 0: "uniform", 1: "float", 2: "float", 3: "depth", 4: "float", 5: "positionOutput", 6: "output", 7: "positionOutput", 8: "position", 9: "float" },
    initialTemporal: { 0: "uniform", 1: "read", 2: "read", 3: "read", 4: "read", 5: "read", 6: "write", 8: "float", 9: "position", 10: "position" },
    spatialReuse: { 0: "uniform", 1: "read", 5: "read", 6: "write", 8: "float", 9: "position" },
    shade: { 0: "uniform", 1: "read", 2: "read", 3: "read", 4: "read", 5: "read", 6: "read", 7: "position", 8: "float", 12: "output", 13: "output" },
    temporal: { 0: "uniform", 1: "float", 2: "float", 3: "float", 4: "position", 5: "position", 6: "position", 7: "float", 8: "output", 16: "float", 17: "float", 18: "output" },
    atrous: { 0: "uniform", 1: "float", 3: "float", 4: "position", 8: "output", 9: "uniform", 16: "float", 18: "output" },
  };
  async function compute(module: GPUShaderModule, entryPoint: string) {
    const spec = layouts[entryPoint];
    const pipelineLayout = spec ? device.createPipelineLayout({ bindGroupLayouts: [layout(spec)] }) : "auto";
    return device.createComputePipelineAsync({ label: entryPoint, layout: pipelineLayout, compute: { module, entryPoint } });
  }
  const [staticLights, dynamicLights, cellRanges, clearLightCounts, scanLightCells, scanLightBlocks, scatterLightCells, initialTemporal, spatialReuse, shade, temporal, atrous, bloomExtract, bloomBlur, gather] = await Promise.all([
    compute(lightModule, "staticLights"), compute(lightModule, "dynamicLights"), compute(lightModule, "cellRanges"),
    compute(lightModule, "clearLightCounts"), compute(lightModule, "scanLightCells"), compute(lightModule, "scanLightBlocks"), compute(lightModule, "scatterLightCells"),
    compute(restirModule, "initialTemporal"), compute(restirModule, "spatialReuse"), compute(visibilityModule, "shade"),
    compute(postModule, "temporal"), compute(postModule, "atrous"), compute(postModule, "bloomExtract"), compute(postModule, "bloomBlur"), compute(gatherModule, "gather")
  ]);
  const compositeLayout = layout({ 0: "uniform", 1: "float", 3: "float", 4: "position", 10: "float", 12: "sampler", 13: "float", 14: "float", 15: "depth", 16: "float", 19: "float" }, GPUShaderStage.FRAGMENT);
  const composite = await device.createRenderPipelineAsync({
    label: "Native material and bilateral lighting reconstruction",
    layout: device.createPipelineLayout({ bindGroupLayouts: [compositeLayout] }), vertex: { module: postModule, entryPoint: "compositeVS" },
    fragment: { module: postModule, entryPoint: "compositeFS", targets: [{ format: "rgba16float" }] }
  });
  const present = await device.createRenderPipelineAsync({
    label: "Native edge antialiasing and tone mapping", layout: "auto",
    vertex: { module: postModule, entryPoint: "compositeVS" }, fragment: { module: postModule, entryPoint: "presentFS", targets: [{ format }] }
  });
  const sceneCapacity = buildings.primitiveCapacity + streets.fixtureCount * 4 + streets.walkCount * 4;
  const scenePrimitives = buffer("Static city shadow primitives", Math.max(1, sceneCapacity) * 48);
  const sceneArguments = buffer("Static city shadow primitive count", 16);
  const sceneCounts = buffer("Static street geometry counts", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(sceneCounts, 0, new Uint32Array([streets.fixtureCount, streets.walkCount, 0, 0]));
  const assembleScene = await compute(sceneModule, "assembleScene");
  const staticBvh = await createBvh(device, scenePrimitives, sceneCapacity, sceneArguments, [extent[0], 320, extent[1]]);
  const staticSort = await createRadixSort(device, staticCount, staticKeys);
  let movingBvh: Bvh;
  let lightBuffer: GPUBuffer, dynamicKeys: GPUBuffer, movingPrimitives: GPUBuffer;
  let vehicleCapacity = 0, ready = false, destroyed = false;
  let dynamicOwned: GPUBuffer[] = [];
  async function reservePopulation(count: number) {
    if (count <= vehicleCapacity) {
      motionDirty = true;
      ready = true;
      return;
    }
    ready = false;
    const capacity = 2 ** Math.ceil(Math.log2(Math.max(1, count)));
    const nextOwned: GPUBuffer[] = [];
    function allocate(label: string, bytes: number) { const b = buffer(label, bytes); nextOwned.push(b); return b; }
    try {
      const nextPrimitives = allocate("Moving vehicle shadow geometry", capacity * 9 * 48);
      const nextKeys = allocate("Moving light cell keys", capacity * 4 * 8);
      const nextLights = allocate("Window, street and vehicle light records", (staticCount + capacity * 4) * 80);
      const nextBvh = await createBvh(device, nextPrimitives, capacity * 9, buildings.drawArguments, [extent[0], 320, extent[1]], poses);
      movingBvh?.destroy();
      dynamicOwned.forEach(b => b.destroy());
      movingPrimitives = nextPrimitives;
      dynamicKeys = nextKeys;
      lightBuffer = nextLights;
      movingBvh = nextBvh;
      dynamicOwned = nextOwned;
      vehicleCapacity = capacity;
      staticReady = false;
      historyReady = false;
      ready = !destroyed;
    }
    catch (error) {
      nextOwned.forEach(b => b.destroy());
      ready = vehicleCapacity > 0 && !destroyed;
      throw error;
    }
  }
  let lastVehicleCount = -1, lastMotionVersion = Number.NaN, motionDirty = true;
  let sceneReady = false, staticReady = false, historyReady = false, frameNumber = 0, width = 0, height = 0, historyIndex = 0;
  await reservePopulation(Math.max(1, initialCount));
  let nativeTextures: GPUTexture[] = [], lightingTextures: GPUTexture[] = [], reservoirs: GPUBuffer[] = [];
  let gbuffer: GPUTexture[] = [], depth: GPUTexture, previousSurface: GPUTexture, previousNormal: GPUTexture;
  let guideSurface: GPUTexture, guideNormal: GPUTexture, guideMotion: GPUTexture;
  let raw: GPUTexture, rawSpecular: GPUTexture, nativeHDR: GPUTexture;
  let history: GPUTexture[] = [], specularHistory: GPUTexture[] = [], filtered: GPUTexture[] = [], filteredSpecular: GPUTexture[] = [], bloom: GPUTexture[] = [];
  let nativeWidth = 0, nativeHeight = 0, autoWidth = 800, lastAutoAdjust = -120;
  const samplesPerPixel = 2;
  let settings: LightingSettings = { preset: "dusk", mode: "restir", scale: 0, denoise: true, candidates: 16, bloom: 0.018 };
  function invalidate() { historyReady = false; }
  function allocateTexture(list: GPUTexture[], label: string, w: number, h: number, textureFormat: GPUTextureFormat = "rgba16float", usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING) {
    const result = device.createTexture({ label, size: [w, h], format: textureFormat, usage });
    list.push(result);
    return result;
  }
  function resize(canvasWidth: number, canvasHeight: number) {
    const nativeChanged = canvasWidth !== nativeWidth || canvasHeight !== nativeHeight;
    if (nativeChanged) {
      nativeTextures.forEach(t => t.destroy());
      nativeTextures = [];
      nativeWidth = canvasWidth;
      nativeHeight = canvasHeight;
      const surfaceUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      gbuffer = Array.from({ length: 4 }, (_, i) => allocateTexture(nativeTextures, `Native ${["material", "normal", "emission", "motion"][i]}`, nativeWidth, nativeHeight, "rgba16float", surfaceUsage));
      depth = allocateTexture(nativeTextures, "Native reverse-Z depth", nativeWidth, nativeHeight, "depth32float", surfaceUsage);
      nativeHDR = allocateTexture(nativeTextures, "Native reconstructed HDR", nativeWidth, nativeHeight, "rgba16float", surfaceUsage);
      bloom = [0, 1].map(i => allocateTexture(nativeTextures, `Native bloom ${i}`, Math.ceil(nativeWidth / 4), Math.ceil(nativeHeight / 4)));
    }
    const pixels = Math.max(1, canvasWidth * canvasHeight);
    const requested = settings.scale > 0 ? settings.scale : Math.min(1, autoWidth / canvasWidth, Math.sqrt(400000 / pixels));
    const scale = Math.min(requested, Math.sqrt(device.limits.maxStorageBufferBindingSize / (pixels * 32 * samplesPerPixel)));
    const w = Math.max(1, Math.floor(canvasWidth * scale)), h = Math.max(1, Math.floor(canvasHeight * scale));
    if (!nativeChanged && w === width && h === height)
      return;
    lightingTextures.forEach(t => t.destroy());
    reservoirs.forEach(b => b.destroy());
    lightingTextures = [];
    width = w;
    height = h;
    historyReady = false;
    bindGroupCache = new WeakMap();
    const texture = (label: string, textureFormat: GPUTextureFormat = "rgba16float", usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING) => allocateTexture(lightingTextures, label, w, h, textureFormat, usage);
    guideSurface = texture("Lighting world positions", "rgba32float", GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
    guideNormal = texture("Lighting normal and roughness", "rgba16float", GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
    guideMotion = texture("Lighting reprojection and matched history", "rgba32float");
    previousSurface = texture("Previous lighting world positions", "rgba32float", GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
    previousNormal = texture("Previous lighting normals", "rgba16float", GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
    raw = texture("Sampled diffuse irradiance");
    rawSpecular = texture("Sampled specular radiance");
    history = [texture("Diffuse history A"), texture("Diffuse history B")];
    specularHistory = [texture("Specular history A"), texture("Specular history B")];
    filtered = [texture("Diffuse filter A"), texture("Diffuse filter B")];
    filteredSpecular = [texture("Specular filter A"), texture("Specular filter B")];
    reservoirs = Array.from({ length: 3 }, (_, i) => buffer(`Independent light reservoirs ${i}`, w * h * 32 * samplesPerPixel, GPUBufferUsage.STORAGE));
  }
  let bindGroupCache = new WeakMap<GPUComputePipeline | GPURenderPipeline, Map<string, GPUBindGroup>>();
  const objectIds = new WeakMap<object, number>();
  let nextObjectId = 1;
  function objectId(object: object) {
    let id = objectIds.get(object); if (id === undefined) {
      id = nextObjectId++;
      objectIds.set(object, id);
    } return id;
  }
  function group(pipeline: GPUComputePipeline | GPURenderPipeline, entries: [number, GPUBindingResource][]) {
    let cache = bindGroupCache.get(pipeline);
    if (!cache) {
      cache = new Map();
      bindGroupCache.set(pipeline, cache);
    }
    const key = entries.map(([binding, resource]) => {
      if ("buffer" in resource) {
        return `${binding}:b${objectId(resource.buffer)}:${resource.offset ?? 0}:${resource.size ?? 0}`;
      }
      return `${binding}:r${objectId(resource)}`;
    }).join("|");
    let result = cache.get(key);
    if (!result) {
      result = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: entries.map(([binding, resource]) => ({ binding, resource })) });
      cache.set(key, result);
    }
    return result;
  }
  const resource = (b: GPUBuffer) => ({ buffer: b });
  const textureViews = new WeakMap<GPUTexture, GPUTextureView>();
  const view = (t: GPUTexture) => {
    let result = textureViews.get(t); if (!result) {
      result = t.createView();
      textureViews.set(t, result);
    } return result;
  };
  function dispatch(encoder: GPUCommandEncoder, pipeline: GPUComputePipeline, entries: [number, GPUBindingResource][], x = Math.ceil(width / 8), y = Math.ceil(height / 8), timestampWrites?: GPUComputePassTimestampWrites) {
    const pass = encoder.beginComputePass({ label: pipeline.label, timestampWrites });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group(pipeline, entries));
    pass.dispatchWorkgroups(x, y, pipeline === initialTemporal || pipeline === spatialReuse ? samplesPerPixel : 1);
    pass.end();
  }
  const filterUniforms = [1, 2, 4].map(stride => { const b = buffer("Atrous stride and outlier rejection", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); device.queue.writeBuffer(b, 0, new Uint32Array([stride, stride === 1 ? 1 : 0, 0, 0])); return b; });
  const blurUniforms = [[0, 1, 0, 0], [0, 0, 1, 0]].map(data => { const b = buffer("Bloom filter direction", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); device.queue.writeBuffer(b, 0, new Uint32Array(data)); return b; });
  const queries = device.features.has("timestamp-query") ? device.createQuerySet({ type: "timestamp", count: 8 }) : undefined;
  const resolved = queries ? buffer("Lighting stage timestamps", 64, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC) : undefined;
  const readback = queries ? buffer("Lighting timestamp readback", 64, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST) : undefined;
  let timingPending = false, timings: number[] = [];
  return {
    previousPoses, get ready() { return ready; }, reservePopulation, invalidate,
    get timings() { return timings; }, get resolution() { return [width, height] as const; },
    get nativeResolution() { return [nativeWidth, nativeHeight] as const; },
    configure(next: Partial<LightingSettings>) {
      if (next.scale !== undefined && next.scale !== settings.scale)
        autoWidth = 800; settings = { ...settings, ...next }; invalidate();
    },
    prepare(canvasWidth: number, canvasHeight: number, current: Float32Array, previous: Float32Array, eye: ArrayLike<number>, count: number) {
      resize(canvasWidth, canvasHeight);
      const preset = PRESETS[settings.preset], sunLength = Math.hypot(...preset.sun);
      frameFloats.set(mat4.inverse(current), 0);
      frameFloats.set(previous, 16);
      frameFloats.set([eye[0], eye[1], eye[2], preset.fog], 32);
      frameFloats.set([...preset.sun.map(v => v / sunLength), 0], 36);
      frameFloats.set(preset.sunColor, 40);
      frameFloats.set(preset.ambient, 44);
      frameInts.set([width, height, frameNumber, historyReady ? 1 : 0], 48);
      frameInts.set([buildings.primitiveCapacity, streets.fixtureCount, count, settings.mode === "ris" ? 0 : settings.mode === "temporal" ? 2 : 1], 52);
      frameFloats.set([cellSize, gridWidth, gridHeight, preset.exposure], 56);
      frameFloats.set([settings.candidates, settings.denoise ? 1 : 0, samplesPerPixel, settings.bloom], 60);
      device.queue.writeBuffer(uniform, 0, frameData);
      return {
        colorAttachments: gbuffer.map(t => ({ view: view(t), clearValue: [0, 0, 0, 0] as GPUColor, loadOp: "clear" as const, storeOp: "store" as const })),
        depthStencilAttachment: { view: view(depth), depthClearValue: 0, depthLoadOp: "clear" as const, depthStoreOp: "store" as const }
      };
    },
    encode(encoder: GPUCommandEncoder, target: GPUTextureView, sky: GPUTextureView, count: number, motionVersion = frameNumber) {
      const u = resource(uniform);
      dispatch(encoder, gather, [[0, u], [1, view(gbuffer[0])], [2, view(gbuffer[1])], [3, view(depth)], [4, view(gbuffer[3])],
      [5, view(guideSurface)], [6, view(guideNormal)], [7, view(guideMotion)], [8, view(previousSurface)], [9, view(previousNormal)]]);
      if (!staticReady) {
        if (!sceneReady) {
          dispatch(encoder, assembleScene, [[0, resource(buildings.primitiveBuffer)], [1, resource(buildings.drawArguments)],
          [2, resource(streets.fixtureBuffer)], [3, resource(streets.walkBuffer)], [4, resource(scenePrimitives)],
          [5, resource(sceneArguments)], [6, resource(sceneCounts)]], Math.max(1, Math.ceil(sceneCapacity / 64)), 1);
          staticBvh.encode(encoder);
          sceneReady = true;
        }
        dispatch(encoder, staticLights, [[0, u], [1, resource(lightBuffer)], [2, resource(buildings.primitiveBuffer)], [3, resource(buildings.drawArguments)],
        [4, resource(streets.fixtureBuffer)], [6, resource(staticKeys)]], Math.max(1, Math.ceil(staticCount / 64)), 1);
        staticSort.encode(encoder);
        staticReady = true;
      }
      const motionUpdated = motionDirty || count !== lastVehicleCount || motionVersion !== lastMotionVersion;
      if (motionUpdated) {
        movingBvh.encode(encoder, count, queries, frameNumber % 16 !== 0 && count === lastVehicleCount);
        lastVehicleCount = count;
        const cellGroups = Math.ceil(gridWidth * gridHeight / 64);
        dispatch(encoder, clearLightCounts, [[0, u], [10, resource(lightCounts)]], cellGroups, 1);
        dispatch(encoder, dynamicLights, [[0, u], [1, resource(lightBuffer)], [5, resource(poses)], [6, resource(dynamicKeys)], [10, resource(lightCounts)]], Math.ceil(vehicleCapacity * 4 / 64), 1);
        dispatch(encoder, scanLightCells, [[0, u], [9, resource(cells)], [10, resource(lightCounts)], [11, resource(lightBlocks)]], Math.ceil(gridWidth * gridHeight / 128), 1);
        dispatch(encoder, scanLightBlocks, [[0, u], [11, resource(lightBlocks)], [12, resource(lightBlockPrefixes)]], 1, 1);
        dispatch(encoder, clearLightCounts, [[0, u], [10, resource(lightCounts)]], cellGroups, 1);
        dispatch(encoder, scatterLightCells, [[0, u], [1, resource(lightBuffer)], [6, resource(dynamicKeys)], [9, resource(cells)], [10, resource(lightCounts)], [12, resource(lightBlockPrefixes)]], Math.ceil(vehicleCapacity * 4 / 64), 1);
        dispatch(encoder, cellRanges, [[0, u], [7, resource(staticKeys)], [9, resource(cells)], [12, resource(lightBlockPrefixes)]], cellGroups, 1, undefined);
        lastMotionVersion = motionVersion;
        motionDirty = false;
      }
      const shared: [number, GPUBindingResource][] = [[0, u], [1, resource(lightBuffer)], [2, resource(staticKeys)], [3, resource(dynamicKeys)], [4, resource(cells)],
      [8, view(guideNormal)], [9, view(guideSurface)]];
      dispatch(encoder, initialTemporal, [...shared, [5, resource(reservoirs[0])], [6, resource(reservoirs[1])],
      [10, view(guideMotion)]], undefined, undefined, queries ? { querySet: queries, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } : undefined);
      dispatch(encoder, spatialReuse, [[0, u], [1, resource(lightBuffer)], [5, resource(reservoirs[1])], [6, resource(reservoirs[2])],
      [8, view(guideNormal)], [9, view(guideSurface)]]);
      // Retain pre-spatial reservoirs for temporal reuse to limit sample correlation.
      dispatch(encoder, shade, [[0, u], [1, resource(lightBuffer)], [2, resource(reservoirs[2])],
      [3, resource(scenePrimitives)], [4, resource(staticBvh.nodes)], [5, resource(movingPrimitives)], [6, resource(movingBvh.nodes)],
      [7, view(guideSurface)], [8, view(guideNormal)], [12, view(raw)], [13, view(rawSpecular)]], undefined, undefined, queries ? { querySet: queries, beginningOfPassWriteIndex: 4, endOfPassWriteIndex: 5 } : undefined);
      let currentDiffuse = raw, currentSpecular = rawSpecular;
      if (settings.denoise) {
        // Reject spatial outliers before temporal accumulation.
        dispatch(encoder, atrous, [[0, u], [1, view(raw)], [3, view(guideNormal)], [4, view(guideSurface)], [8, view(filtered[0])],
        [9, resource(filterUniforms[0])], [16, view(rawSpecular)], [18, view(filteredSpecular[0])]]);
        currentDiffuse = filtered[0];
        currentSpecular = filteredSpecular[0];
      }
      const outputHistory = history[historyIndex], inputHistory = history[1 - historyIndex];
      const outputSpecular = specularHistory[historyIndex], inputSpecular = specularHistory[1 - historyIndex];
      dispatch(encoder, temporal, [[0, u], [1, view(currentDiffuse)], [2, view(inputHistory)], [3, view(guideNormal)], [4, view(guideSurface)],
      [5, view(guideMotion)], [6, view(previousSurface)], [7, view(previousNormal)], [8, view(outputHistory)],
      [16, view(currentSpecular)], [17, view(inputSpecular)], [18, view(outputSpecular)]], undefined, undefined, queries ? { querySet: queries, beginningOfPassWriteIndex: 6, endOfPassWriteIndex: 7 } : undefined);
      let image = outputHistory, specularImage = outputSpecular;
      if (settings.denoise) {
        filterUniforms.forEach((parameters, i) => {
          if (i === 0) return;
          const output = filtered[i % 2], specularOutput = filteredSpecular[i % 2];
          dispatch(encoder, atrous, [[0, u], [1, view(image)], [3, view(guideNormal)], [4, view(guideSurface)], [8, view(output)],
          [9, resource(parameters)], [16, view(specularImage)], [18, view(specularOutput)]]);
          image = output;
          specularImage = specularOutput;
        });
      }
      const materialPass = encoder.beginRenderPass({ label: "Native material reconstruction", colorAttachments: [{ view: view(nativeHDR), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      materialPass.setPipeline(composite);
      materialPass.setBindGroup(0, group(composite, [[0, u], [1, view(image)], [3, view(guideNormal)], [4, view(guideSurface)],
      [10, view(gbuffer[2])], [12, sampler], [13, view(gbuffer[0])], [14, view(gbuffer[1])], [15, view(depth)], [16, view(specularImage)], [19, sky]]));
      materialPass.draw(3);
      materialPass.end();
      const bloomWidth = Math.ceil(Math.ceil(nativeWidth / 4) / 8), bloomHeight = Math.ceil(Math.ceil(nativeHeight / 4) / 8);
      dispatch(encoder, bloomExtract, [[0, u], [1, view(nativeHDR)], [8, view(bloom[0])]], bloomWidth, bloomHeight);
      blurUniforms.forEach((parameters, i) => dispatch(encoder, bloomBlur, [[1, view(bloom[i % 2])], [8, view(bloom[1 - i % 2])], [9, resource(parameters)]], bloomWidth, bloomHeight));
      const pass = encoder.beginRenderPass({ label: "Native antialiased HDR presentation", colorAttachments: [{ view: target, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(present);
      pass.setBindGroup(0, group(present, [[0, u], [1, view(nativeHDR)], [11, view(bloom[0])], [12, sampler]]));
      pass.draw(3);
      pass.end();
      encoder.copyTextureToTexture({ texture: guideSurface }, { texture: previousSurface }, [width, height]);
      encoder.copyTextureToTexture({ texture: guideNormal }, { texture: previousNormal }, [width, height]);
      if (count > 0)
        encoder.copyBufferToBuffer(poses, 0, previousPoses, 0, count * 32);
      if (queries && resolved && readback && !timingPending && frameNumber % 45 === 0) {
        encoder.resolveQuerySet(queries, 0, 8, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, readback, 0, 64);
        timingPending = true;
        void device.queue.onSubmittedWorkDone().then(async () => {
          // mapAsync is issued after the caller submits this frame.
          await readback.mapAsync(GPUMapMode.READ);
          const values = new BigUint64Array(readback.getMappedRange());
          const measured = [0, 2, 4, 6].map(i => Number(values[i + 1] - values[i]) / 1e6);
          timings = measured.every(value => Number.isFinite(value) && value >= 0) ? measured : [];
          if (timings.length && !motionUpdated)
            timings[0] = 0;
          readback.unmap();
          if (settings.scale === 0 && frameNumber - lastAutoAdjust > 120 && timings.length) {
            const shadeTime = timings[2];
            const requested = shadeTime > 13 ? Math.max(480, Math.floor(autoWidth * Math.sqrt(10 / shadeTime))) : shadeTime < 6 ? Math.min(800, Math.floor(autoWidth * 1.12)) : autoWidth;
            if (Math.abs(requested - autoWidth) > autoWidth * 0.10) {
              autoWidth = requested;
              lastAutoAdjust = frameNumber;
            }
          }
        }).catch(() => { }).finally(() => { timingPending = false; });
      }
      [reservoirs[0], reservoirs[1]] = [reservoirs[1], reservoirs[0]];
      historyIndex = 1 - historyIndex;
      historyReady = true;
      frameNumber++;
    }, destroy() { destroyed = true; ready = false; queries?.destroy(); staticBvh.destroy(); movingBvh.destroy(); staticSort.destroy(); nativeTextures.forEach(t => t.destroy()); lightingTextures.forEach(t => t.destroy()); owned.forEach(b => b.destroy()); },
  };
}
