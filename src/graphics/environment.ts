import { mat4, vec3 } from "wgpu-matrix";
import common from "./environment.wgsl?raw";
import skyShader from "./sky.wgsl?raw";
import { compileShader } from "./gpuShader";

export { common as environmentShader };

export async function createEnvironment(device: GPUDevice, _format: GPUTextureFormat, width: number, depth: number, stopLineDistance: number) {
  const extent = Math.max(width, depth);
  const buffer = device.createBuffer({
    label: "Atmosphere and sun uniforms", size: 128,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  const noise = device.createTexture({
    label: "GPU procedural cloud density", size: [64, 64, 64], dimension: "3d",
    format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
  });
  const noiseSampler = device.createSampler({
    addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat",
    minFilter: "linear", magFilter: "linear"
  });
  const linear = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  const module = await compileShader(device, "Atmosphere and volumetric clouds", common + skyShader);
  const noisePipeline = await device.createComputePipelineAsync({
    label: "Generate periodic 3D cloud noise", layout: "auto",
    compute: { module, entryPoint: "generateNoise" }
  });
  const skyCompute = await device.createComputePipelineAsync({
    label: "Atmospheric scattering and cloud ray marching", layout: "auto",
    compute: { module, entryPoint: "renderSky" }
  });
  const noiseGroup = device.createBindGroup({
    layout: noisePipeline.getBindGroupLayout(0),
    entries: [{ binding: 7, resource: noise.createView() }]
  });
  const initialize = device.createCommandEncoder();
  const pass = initialize.beginComputePass({ label: "Initialize cloud noise volume" });
  pass.setPipeline(noisePipeline); pass.setBindGroup(0, noiseGroup); pass.dispatchWorkgroups(16, 16, 16); pass.end();
  device.queue.submit([initialize.finish()]);

  let preset: "day" | "dusk" | "night" = "dusk";
  let sun = vec3.normalize(vec3.create(-0.55, 0.65, -0.45));
  const uniforms = new Float32Array(32);
  let skyTextures: GPUTexture[] = [];
  let skyViews: GPUTextureView[] = [];
  let computeGroups: GPUBindGroup[] = [];
  let skyWidth = 0, skyHeight = 0;
  let current = 0, frame = 0;
  let historyReady = false;
  const previousViewProjection = new Float32Array(16);

  return {
    buffer,
    get skyView() { return skyViews[current]; },
    setPreset(value: "day" | "dusk" | "night") {
      if (value === preset) return;
      preset = value; historyReady = false;
    },
    update(viewProjection: Float32Array, eye: readonly number[] | Float32Array, time: number, widthPixels: number, heightPixels: number) {
      const nextWidth = Math.max(1, Math.min(768, Math.ceil(widthPixels / 3)));
      const nextHeight = Math.max(1, Math.ceil(heightPixels * nextWidth / widthPixels));
      const resized = nextWidth !== skyWidth || nextHeight !== skyHeight;
      const stationary = previousViewProjection.every((value, index) => Math.abs(value - viewProjection[index]) < 0.000001);
      sun = vec3.normalize(vec3.create(...(preset === "dusk" ? [-0.85, 0.08, -0.45] as const : [-0.55, 0.65, -0.45] as const)));
      uniforms.set([sun[0], sun[1], sun[2], preset === "day" ? 1 : preset === "dusk" ? 0.08 : 0.003], 20);
      uniforms.set(mat4.inverse(viewProjection), 0);
      uniforms.set([eye[0], eye[1], eye[2], stationary && historyReady && !resized ? 0.82 : 0], 16);
      uniforms.set([time, Math.max(650, extent * 0.6), Math.max(320, extent * 0.12), frame++], 24);
      uniforms.set([widthPixels, heightPixels, extent, stopLineDistance], 28);
      previousViewProjection.set(viewProjection);
      device.queue.writeBuffer(buffer, 0, uniforms);
      if (!resized) return;
      skyTextures.forEach(texture => texture.destroy());
      skyWidth = nextWidth; skyHeight = nextHeight;
      historyReady = false;
      skyTextures = [0, 1].map(index => device.createTexture({
        label: `Atmosphere history ${index}`,
        size: [skyWidth, skyHeight], format: "rgba16float",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
      }));
      const views = skyTextures.map(texture => texture.createView());
      skyViews = views;
      computeGroups = views.map((view, index) => device.createBindGroup({
        layout: skyCompute.getBindGroupLayout(0), entries: [
          { binding: 1, resource: { buffer } }, { binding: 4, resource: view },
          { binding: 6, resource: linear }, { binding: 8, resource: noise.createView() },
          { binding: 9, resource: noiseSampler }, { binding: 10, resource: views[1 - index] }]
      }));

    },
    encode(encoder: GPUCommandEncoder) {
      current = 1 - current;
      const pass = encoder.beginComputePass({ label: "Sky and clouds" });
      pass.setPipeline(skyCompute); pass.setBindGroup(0, computeGroups[current]);
      pass.dispatchWorkgroups(Math.ceil(skyWidth / 8), Math.ceil(skyHeight / 8)); pass.end();
      historyReady = true;
    },
    destroy() { skyTextures.forEach(texture => texture.destroy()); noise.destroy(); buffer.destroy(); },
  };
}

export type RenderEnvironment = Awaited<ReturnType<typeof createEnvironment>>;
