import { samplePath } from "../city/geometry";
import { buildVehicleRoadData } from "../vehicles/roadAdapter";
import type { RoadGraph } from "../city/types";
import { surfaceShader, surfaceTargets } from "./gbuffer";
import shader from "./trafficSignals.wgsl?raw";
import { packSignalState, signalShaderSource } from "../trafficForecast/signalControl";
import type { ControlledSignalState } from "../trafficForecast/signalControl";

const CLOCK_BYTES = 16;

/** Draw the end-of-frame signal snapshot used by vehicle admission. */
export async function createTrafficSignalRenderer(
  device: GPUDevice,
  _format: GPUTextureFormat,
  cameraBuffer: GPUBuffer,
  graph: RoadGraph,
  laneWidth: number,
  signalLookupBytes: number,
) {
  const packed = new Float32Array(graph.segments.length * 4);
  const packedIds = new Uint32Array(packed.buffer);
  for (const segment of buildVehicleRoadData(graph, laneWidth).segments) {
    const sample = samplePath(segment.path, segment.length - laneWidth - 1);
    const [dx, dz] = sample.direction;
    packed.set([
      sample.position[0] - dz * laneWidth * 0.6,
      sample.position[1] + dx * laneWidth * 0.6,
      Math.atan2(dz, dx),
    ], segment.id * 4);
    // Share the simulator's approach axis, including on the curved network segments
    const approach = Math.abs(segment.direction[0]) >= Math.abs(segment.direction[1]) ? 0 : 1;
    packedIds[segment.id * 4 + 3] = segment.toNodeId * 2 + approach;
  }
  const signalBuffer = device.createBuffer({
    label: "Traffic signal positions",
    size: Math.max(16, packed.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (packed.byteLength) device.queue.writeBuffer(signalBuffer, 0, packed);
  const timeBuffer = device.createBuffer({
    label: "Traffic signal state and simulation clock",
    size: CLOCK_BYTES + signalLookupBytes,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const module = device.createShaderModule({ label: "Traffic signal shader", code: surfaceShader + signalShaderSource(shader, signalLookupBytes) });
  const pipeline = await device.createRenderPipelineAsync({
    label: "Traffic signals",
    layout: "auto",
    vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: surfaceTargets },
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
  const uniform = new ArrayBuffer(CLOCK_BYTES + signalLookupBytes);
  const lookup = new Uint32Array(uniform, CLOCK_BYTES);
  const view = new DataView(uniform);
  return {
    update(simulationTime: number, states: readonly ControlledSignalState[] = []) {
      view.setFloat32(0, simulationTime, true);
      lookup.fill(0);
      packSignalState(view, CLOCK_BYTES, states);
      device.queue.writeBuffer(timeBuffer, 0, uniform);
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
