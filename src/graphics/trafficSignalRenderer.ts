import { samplePath } from "../city/geometry";
import { buildVehicleRoadData } from "../vehicles/roadAdapter";
import type { RoadGraph } from "../city/types";
import shader from "./trafficSignals.wgsl?raw";

/** Small approach signals; their phases share the vehicle system's frozen clock. */
export async function createTrafficSignalRenderer(
  device: GPUDevice,
  format: GPUTextureFormat,
  cameraBuffer: GPUBuffer,
  graph: RoadGraph,
  laneWidth: number,
) {
  const packed = new Float32Array(graph.segments.length * 4);
  for (const segment of buildVehicleRoadData(graph, laneWidth).segments) {
    const sample = samplePath(segment.path, segment.length - laneWidth - 1);
    const [dx, dz] = sample.direction;
    packed.set([
      sample.position[0] - dz * laneWidth * 0.6,
      sample.position[1] + dx * laneWidth * 0.6,
      Math.atan2(dz, dx),
      Math.abs(segment.direction[0]) >= Math.abs(segment.direction[1]) ? 0 : 1,
    ], segment.id * 4);
  }
  const signalBuffer = device.createBuffer({
    label: "Traffic signal positions",
    size: Math.max(16, packed.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (packed.byteLength) device.queue.writeBuffer(signalBuffer, 0, packed);
  const timeBuffer = device.createBuffer({
    label: "Traffic signal simulation clock",
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const module = device.createShaderModule({ label: "Traffic signal shader", code: shader });
  const pipeline = await device.createRenderPipelineAsync({
    label: "Traffic signals",
    layout: "auto",
    vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: [{ format }] },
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
      { binding: 1, resource: { buffer: signalBuffer } },
      { binding: 2, resource: { buffer: timeBuffer } },
    ],
  });
  const clock = new Float32Array(4);
  return {
    update(simulationTime: number) {
      clock[0] = simulationTime;
      device.queue.writeBuffer(timeBuffer, 0, clock);
    },
    draw(pass: GPURenderPassEncoder) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(36 * 5, graph.segments.length);
    },
    destroy() {
      signalBuffer.destroy();
      timeBuffer.destroy();
    },
  };
}
