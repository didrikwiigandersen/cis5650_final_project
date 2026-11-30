import type { RoadGraph } from "../city/types";
import { samplePath } from "../city/geometry";
import { compileShader } from "./gpuShader";
import { surfaceShader, surfaceTargets } from "./gbuffer";
import shapes from "./vehicleShape.wgsl?raw";
import streetShapes from "./streetShape.wgsl?raw";
import shader from "./streetScene.wgsl?raw";
export async function createStreetScene(device: GPUDevice, camera: GPUBuffer, graph: RoadGraph) {
  const fixtures: number[] = [], walks: number[] = [];
  for (const street of graph.streets) {
    const length = street.centerline.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - street.centerline[i][0], p[1] - street.centerline[i][1]), 0);
    const halfWidth = street.laneWidth * (street.oneWay ? 0.5 : 1);
    for (let distance = graph.junctionRadius + 8; distance < length - graph.junctionRadius - 6; distance += 28) {
      const sample = samplePath(street.centerline, distance);
      const yaw = Math.atan2(sample.direction[1], sample.direction[0]);
      for (const side of [-1, 1])
        fixtures.push(sample.position[0], sample.position[1], yaw, side * (halfWidth + 1.1));
    }
    let along = 0;
    for (let i = 1; i < street.centerline.length; i++) {
      const a = street.centerline[i - 1], b = street.centerline[i];
      const segmentLength = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const from = Math.max(0, graph.junctionRadius + 1 - along), to = Math.min(segmentLength, length - graph.junctionRadius - 1 - along);
      if (to > from) {
        const yaw = Math.atan2(b[1] - a[1], b[0] - a[0]), middle = (from + to) * 0.5;
        walks.push(a[0] + Math.cos(yaw) * middle, a[1] + Math.sin(yaw) * middle, yaw, halfWidth, to - from, 0, 0, 0);
      }
      along += segmentLength;
    }
  }
  function upload(label: string, data: number[]) {
    const buffer = device.createBuffer({ label, size: Math.max(16, data.length * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (data.length)
      device.queue.writeBuffer(buffer, 0, new Float32Array(data));
    return buffer;
  }
  const fixtureBuffer = upload("Road samples for GPU street fixtures", fixtures), walkBuffer = upload("Sidewalk strips", walks);
  const module = await compileShader(device, "Street fixtures and sidewalks", surfaceShader + shapes + streetShapes + shader);
  const pipelines = await Promise.all(["fixtureVS", "walkVS"].map(entryPoint => device.createRenderPipelineAsync({
    label: entryPoint, layout: "auto", vertex: { module, entryPoint }, fragment: { module, entryPoint: "streetFS", targets: surfaceTargets },
    primitive: { topology: "triangle-list" }, depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "greater" }
  })));
  const groups = pipelines.map((pipeline, i) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: camera } }, { binding: i + 1, resource: { buffer: i === 0 ? fixtureBuffer : walkBuffer } }
    ]
  }));
  return {
    fixtureBuffer, fixtureCount: fixtures.length / 4, walkBuffer, walkCount: walks.length / 8,
    draw(pass: GPURenderPassEncoder) {
      pipelines.forEach((pipeline, i) => { pass.setPipeline(pipeline); pass.setBindGroup(0, groups[i]); pass.draw(36 * 4, i === 0 ? fixtures.length / 4 : walks.length / 8); });
    }, destroy() { fixtureBuffer.destroy(); walkBuffer.destroy(); }
  };
}
