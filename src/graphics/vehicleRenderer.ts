import shader from "../vehicles.wgsl?raw";

export async function createVehicleRenderer(
  device: GPUDevice,
  format: GPUTextureFormat,
  cameraBuffer: GPUBuffer,
  vehicleBuffer: GPUBuffer,
) {
  const module = device.createShaderModule({ code: shader });
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto",
    vertex: {
      module,
      entryPoint: "vs",
    },
    fragment: {
      module,
      entryPoint: "fs",
      targets: [{ format }],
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
      { binding: 1, resource: { buffer: vehicleBuffer } },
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
