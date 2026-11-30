import code from "./radixSort.wgsl?raw";
import { compileShader } from "./gpuShader";
/** Stable four-bit LSD radix sort. Even pass count leaves the result in input. */
export async function createRadixSort(device: GPUDevice, count: number, input: GPUBuffer) {
  const groups = Math.ceil(count / 128), owned: GPUBuffer[] = [];
  function buffer(label: string, size: number, usage: GPUBufferUsageFlags) {
    const b = device.createBuffer({ label, size: Math.max(16, size), usage });
    owned.push(b);
    return b;
  }
  const scratch = buffer("Radix key scratch", count * 8, GPUBufferUsage.STORAGE);
  const histograms = buffer("Radix block histograms", groups * 16 * 4, GPUBufferUsage.STORAGE);
  const prefixes = buffer("Radix bin and block offsets", groups * 16 * 4, GPUBufferUsage.STORAGE);
  const module = await compileShader(device, "Stable GPU radix sort", code);
  const pipelines = await Promise.all(["histogram", "prefix", "scatter"].map(entryPoint => device.createComputePipelineAsync({
    label: `Radix ${entryPoint}`, layout: "auto", compute: { module, entryPoint }
  })));
  const bindings = [[0, 2, 4], [2, 3, 4], [0, 1, 3, 4]];
  const passes = Array.from({ length: 8 }, (_, i) => {
    const uniform = buffer("Radix digit parameters", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(uniform, 0, new Uint32Array([count, groups, i * 4, 0]));
    const resources = [i % 2 === 0 ? input : scratch, i % 2 === 0 ? scratch : input, histograms, prefixes, uniform];
    return pipelines.map((pipeline, j) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: bindings[j].map(binding => ({ binding, resource: { buffer: resources[binding] } })) }));
  });
  return {
    encode(encoder: GPUCommandEncoder) {
      if (!count)
        return;
      passes.forEach(groupsForPass => pipelines.forEach((pipeline, j) => {
        const pass = encoder.beginComputePass({ label: pipeline.label });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, groupsForPass[j]);
        pass.dispatchWorkgroups(j === 1 ? 1 : groups);
        pass.end();
      }));
    }, destroy() { owned.forEach(b => b.destroy()); }
  };
}
