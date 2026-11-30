import type { RenderEnvironment } from "./environment";
import { surfaceShader, surfaceTargets } from "./gbuffer";
import shapes from "./vehicleShape.wgsl?raw";
import { compileShader } from "./gpuShader";
import shader from "../vehicles.wgsl?raw";

export async function createVehicleRenderer(
  device: GPUDevice,
  _format: GPUTextureFormat,
  cameraBuffer: GPUBuffer,
  vehicleBuffer: GPUBuffer,
  _environment: RenderEnvironment,
  previousVehicles: GPUBuffer,
) {
  const module = await compileShader(device, "Lit vehicles", surfaceShader + shapes + shader);
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto",
    vertex: {
      module,
      entryPoint: "vs",
    },
    fragment: {
      module,
      entryPoint: "fs",
      targets: surfaceTargets,
    },
    primitive: { topology: "triangle-list" },
    depthStencil: {
      format: "depth32float",
      depthWriteEnabled: true,
      depthCompare: "greater",
    },
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: cameraBuffer } },
      { binding: 5, resource: { buffer: previousVehicles } },
      { binding: 4, resource: { buffer: vehicleBuffer } },
    ],
  });

  return function drawVehicles(
    pass: GPURenderPassEncoder,
    vehicleCount: number,
  ): void {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    // Nine cuboid parts (body, glazing, roof, lights, and four wheels).
    pass.draw(36 * 9, vehicleCount);
  };
}
