import type { BuildingInstance } from "../city/types";
import shader from "../buildings.wgsl?raw";
import generator from "./buildingGeneration.wgsl?raw";
import { environmentShader, type RenderEnvironment } from "./environment";
import { compileShader } from "./gpuShader";

const MAX_PARTS = 12;
const VERTEX_BYTES = 48;
const SCAN_GROUP_SIZE = 128;

export async function createBuildingRenderer(
  device: GPUDevice,
  format: GPUTextureFormat,
  cameraBuffer: GPUBuffer,
  buildings: readonly BuildingInstance[],
  environment: RenderEnvironment,
  cityWidth: number,
  cityDepth: number,
  seed: number,
) {
  const count = buildings.length;
  const groups = Math.ceil(count / SCAN_GROUP_SIZE);
  if (groups > SCAN_GROUP_SIZE) {
    throw new RangeError("Building generation supports at most 16,384 lots.");
  }
  const owned: GPUBuffer[] = [];
  function buffer(label: string, bytes: number, usage: GPUBufferUsageFlags) {
    const size = Math.max(4, bytes);
    if (size > device.limits.maxBufferSize ||
      ((usage & GPUBufferUsage.STORAGE) && size > device.limits.maxStorageBufferBindingSize)) {
      throw new RangeError(`${label} exceeds the device buffer limit. Reduce city size.`);
    }
    const result = device.createBuffer({ label, size, usage });
    owned.push(result);
    return result;
  }

  device.pushErrorScope("validation");
  let scopeOpen = true;
  try {
    // The CPU supplies safe lot bounds. The GPU determines heights, styles and mesh parts.
    const lotData = new Float32Array(count * 8);
    buildings.forEach((building, index) => lotData.set(
      [building.center[0], building.center[2], 0, 0, building.size[0], building.size[2], 0, 0], index * 8));
    const lots = buffer("Building lot bounds", Math.max(32, lotData.byteLength),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (lotData.length) device.queue.writeBuffer(lots, 0, lotData);

    const params = buffer("Building generation parameters", 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const parameterData = new ArrayBuffer(32);
    new Uint32Array(parameterData).set([count, groups, seed >>> 0, 0]);
    new Float32Array(parameterData).set([cityWidth, cityDepth, 0, 0], 4);
    device.queue.writeBuffer(params, 0, parameterData);

    const counts = buffer("Building part counts", count * 4, GPUBufferUsage.STORAGE);
    const offsets = buffer("Building part offsets", count * 4, GPUBufferUsage.STORAGE);
    const sums = buffer("Building scan block sums", groups * 4, GPUBufferUsage.STORAGE);
    const groupOffsets = buffer("Building scan block offsets", groups * 4, GPUBufferUsage.STORAGE);
    const vertexBuffer = buffer("GPU-generated building vertices", Math.max(VERTEX_BYTES, count * MAX_PARTS * 36 * VERTEX_BYTES),
      GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC);
    const drawArguments = buffer("GPU-generated building draw arguments", 16,
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);

    const generationModule = await compileShader(device, "Procedural building generation", generator);
    const resources = [params, lots, counts, offsets, sums, groupOffsets, vertexBuffer, drawArguments];
    const entriesByPass = [[0, 2], [0, 2, 3, 4], [0, 4, 5, 7], [0, 1, 2, 3, 5, 6]];
    const pipelines = await Promise.all(["classify", "scanLots", "scanGroups", "generate"].map(entryPoint =>
      device.createComputePipelineAsync({
        label: `Buildings: ${entryPoint}`, layout: "auto", compute: { module: generationModule, entryPoint },
      })));
    const bindGroups = pipelines.map((pipeline, index) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entriesByPass[index].map(binding => ({ binding, resource: { buffer: resources[binding] } })),
    }));
    const encoder = device.createCommandEncoder();
    for (let index = 0; index < pipelines.length; index++) {
      if (!count && index !== 2) continue;
      const pass = encoder.beginComputePass({ label: pipelines[index].label });
      pass.setPipeline(pipelines[index]);
      pass.setBindGroup(0, bindGroups[index]);
      pass.dispatchWorkgroups(index === 2 ? 1 : Math.ceil(count / (index === 3 ? 64 : 128)));
      pass.end();
    }
    device.queue.submit([encoder.finish()]);

    const module = await compileShader(device, "Building facade and shadow shaders", environmentShader + shader);
    const vertexLayout: GPUVertexBufferLayout = {
      arrayStride: VERTEX_BYTES,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 16, format: "float32x3" },
        { shaderLocation: 2, offset: 32, format: "float32x4" },
      ],
    };
    const pipeline = await device.createRenderPipelineAsync({
      label: "Procedural building facades", layout: "auto",
      vertex: { module, entryPoint: "vs", buffers: [vertexLayout] },
      fragment: { module, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "back" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "greater" },
    });
    const shadowPipeline = await device.createRenderPipelineAsync({
      label: "Building shadow casters", layout: "auto",
      vertex: { module, entryPoint: "shadowVS", buffers: [vertexLayout] },
      primitive: { topology: "triangle-list", cullMode: "back" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0), entries: environment.surfaceEntries(cameraBuffer),
    });
    const shadowGroup = device.createBindGroup({
      layout: shadowPipeline.getBindGroupLayout(0), entries: [{ binding: 1, resource: { buffer: environment.buffer } }],
    });
    const validation = await device.popErrorScope();
    scopeOpen = false;
    if (validation) throw new Error(`Building GPU resources: ${validation.message}`);

    return {
      vertexBuffer,
      drawArguments,
      draw(pass: GPURenderPassEncoder) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.setVertexBuffer(0, vertexBuffer);
        pass.drawIndirect(drawArguments, 0);
      },
      drawShadow(pass: GPURenderPassEncoder) {
        pass.setPipeline(shadowPipeline);
        pass.setBindGroup(0, shadowGroup);
        pass.setVertexBuffer(0, vertexBuffer);
        pass.drawIndirect(drawArguments, 0);
      },
      destroy() { owned.forEach(buffer => buffer.destroy()); },
    };
  } catch (error) {
    if (scopeOpen) await device.popErrorScope();
    owned.forEach(buffer => buffer.destroy());
    throw error;
  }
}
