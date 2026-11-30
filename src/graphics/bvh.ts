import code from "./bvh.wgsl?raw";
import shapes from "./vehicleShape.wgsl?raw";
import { compileShader } from "./gpuShader";
import { createRadixSort } from "./radixSort";
export async function createBvh(device: GPUDevice, primitives: GPUBuffer, capacity: number, drawArguments: GPUBuffer, extent: [number, number, number], poses?: GPUBuffer) {
  const owned: GPUBuffer[] = [];
  function buffer(label: string, size: number, usage: GPUBufferUsageFlags) {
    if (size > device.limits.maxStorageBufferBindingSize && (usage & GPUBufferUsage.STORAGE))
      throw new RangeError(`${label} exceeds the GPU storage limit.`);
    const b = device.createBuffer({ label, size: Math.max(48, size), usage });
    owned.push(b);
    return b;
  }
  const keys = buffer("BVH Morton keys", capacity * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const nodes = buffer("Linear BVH nodes", Math.max(1, 2 * capacity - 1) * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const parents = buffer("BVH parent links", Math.max(1, 2 * capacity - 1) * 4, GPUBufferUsage.STORAGE);
  const boundsWork = buffer("BVH large-range reduction queue", 16 + capacity * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
  const params = buffer("BVH construction parameters", 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const empty = poses ?? buffer("Unused BVH vehicle input", 32, GPUBufferUsage.STORAGE);
  const parameterData = new ArrayBuffer(32);
  new Uint32Array(parameterData).set([capacity, poses ? 1 : 0, 0, 0]);
  new Float32Array(parameterData).set([...extent, 0], 4);
  device.queue.writeBuffer(params, 0, parameterData);
  const module = await compileShader(device, "Karras binary radix hierarchy", shapes + code);
  const entries = ["generateVehicles", "generateKeys", "topology", "leafBounds", "internalBounds", "parentLinks", "escapeLinks", "classifyBounds", "prepareBounds"];
  const bindings = [[0, 4, 5], [0, 1, 3, 4], [1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2, 8], [2, 3, 4, 6], [2, 3, 4, 6], [0, 1, 2, 3, 4, 7], [7]];
  const resources = [primitives, keys, nodes, drawArguments, params, empty, parents, boundsWork, boundsWork];
  const pipelines = await Promise.all(entries.map(entryPoint => device.createComputePipelineAsync({ label: `BVH ${entryPoint}`, layout: "auto", compute: { module, entryPoint } })));
  const groups = pipelines.map((pipeline, i) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: bindings[i].map(binding => ({ binding, resource: { buffer: resources[binding] } })) }));
  const sort = await createRadixSort(device, capacity, keys);
  function dispatch(encoder: GPUCommandEncoder, i: number, count: number, timing?: GPUQuerySet) {
    if (!count)
      return;
    const pass = encoder.beginComputePass({ label: pipelines[i].label, timestampWrites: timing ? { querySet: timing, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined });
    pass.setPipeline(pipelines[i]);
    pass.setBindGroup(0, groups[i]);
    pass.dispatchWorkgroups(Math.min(count, 65535), Math.ceil(count / 65535));
    pass.end();
  }
  return {
    nodes, primitives, keys, capacity,
    encode(encoder: GPUCommandEncoder, vehicleCount = 0, timing?: GPUQuerySet, refitOnly = false) {
      if (poses) {
        device.queue.writeBuffer(params, 8, new Uint32Array([vehicleCount]));
        dispatch(encoder, 0, Math.max(1, Math.ceil(vehicleCount * 9 / 64)), timing);
      }
      if (!refitOnly) {
        dispatch(encoder, 1, Math.max(1, Math.ceil(capacity / 64)));
        sort.encode(encoder);
        dispatch(encoder, 2, Math.max(1, Math.ceil(capacity / 64)));
      }
      dispatch(encoder, 3, Math.ceil(capacity / 64));
      encoder.clearBuffer(boundsWork);
      dispatch(encoder, 7, Math.max(1, Math.ceil(capacity / 64)));
      dispatch(encoder, 8, 1);
      const boundsPass = encoder.beginComputePass({ label: "BVH cooperative bounds reductions" });
      boundsPass.setPipeline(pipelines[4]);
      boundsPass.setBindGroup(0, groups[4]);
      boundsPass.dispatchWorkgroupsIndirect(boundsWork, 4);
      boundsPass.end();
      if (!refitOnly) {
        dispatch(encoder, 5, Math.max(1, Math.ceil(capacity / 64)));
        dispatch(encoder, 6, Math.max(1, Math.ceil((2 * capacity - 1) / 64)));
      }
    }, destroy() { sort.destroy(); owned.forEach(b => b.destroy()); }
  };
}
export type Bvh = Awaited<ReturnType<typeof createBvh>>;
