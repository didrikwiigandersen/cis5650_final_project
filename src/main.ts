import { Camera } from "./camera";
import shader from "./plane.wgsl?raw";

import { buildCityVertices } from "./city/buildCityVertices";
import { generateRoadGraph } from "./city/generateRoadGraph";
import { packRoadSegments } from "./city/packRoadSegments";

const canvas = document.querySelector<HTMLCanvasElement>("#scene")!;
const status = document.querySelector<HTMLParagraphElement>("#status")!;

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter)
    throw new Error(
      "WebGPU is unavailable. Open this page in a WebGPU-enabled browser.",
    );

  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu")!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  const config = {
    blocksX: 8,
    blocksZ: 8,
    blockSpacing: 40,
    laneWidth: 3.5,
    buildingDensity: 0.75,
    seed: 12345,
  };

  const graph = generateRoadGraph(config);
  const positions = buildCityVertices(graph, config);

  // GPU setup
  const packedRoads = packRoadSegments(graph.segments, config.laneWidth);
  const roadSegmentsBuffer = device.createBuffer({
    label: "Road segment geometry",
    size: packedRoads.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  device.queue.writeBuffer(roadSegmentsBuffer, 0, packedRoads);
  // ------

  const vertices = device.createBuffer({
    size: positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertices, 0, positions);

  const cameraBuffer = device.createBuffer({
    size: 16 * Float32Array.BYTES_PER_ELEMENT,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const module = device.createShaderModule({ code: shader });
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
  });
  const cameraBindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
  });
  const camera = new Camera(canvas);

  let lastTime = performance.now();
  function frame(now: number) {
    const scale = Math.min(
      devicePixelRatio,
      device.limits.maxTextureDimension2D /
        Math.max(canvas.clientWidth, canvas.clientHeight),
    );
    const width = Math.max(1, Math.round(canvas.clientWidth * scale));
    const height = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;

    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;
    device.queue.writeBuffer(
      cameraBuffer,
      0,
      camera.viewProjection(width / height, dt),
    );

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: [0.54, 0.76, 0.94, 1],
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, cameraBindGroup);
    pass.setVertexBuffer(0, vertices);
    pass.draw(positions.length / 3);
    pass.end();
    device.queue.submit([encoder.finish()]);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((error: Error) => {
  status.textContent = error.message;
  console.error(error);
});
