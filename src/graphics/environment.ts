import { mat4, vec3 } from "wgpu-matrix";
import common from "./environment.wgsl?raw";
import skyShader from "./sky.wgsl?raw";
import { compileShader } from "./gpuShader";

export { common as environmentShader };

export async function createEnvironment(device: GPUDevice, format: GPUTextureFormat, width: number, depth: number) {
  const extent = Math.max(width, depth);
  const buffer = device.createBuffer({ label: "Atmosphere and sun uniforms", size: 192,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const shadow = device.createTexture({ label: "Sun shadow map", size: [2048, 2048], format: "depth32float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const shadowView = shadow.createView();
  const comparison = device.createSampler({ compare: "less-equal", magFilter: "linear", minFilter: "linear" });
  const noise = device.createTexture({ label: "GPU procedural cloud density", size: [64,64,64], dimension: "3d",
    format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
  const noiseSampler = device.createSampler({ addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat",
    minFilter: "linear", magFilter: "linear" });
  const linear = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  const module = await compileShader(device, "Atmosphere and volumetric clouds", common + skyShader);
  const noisePipeline = await device.createComputePipelineAsync({ label: "Generate periodic 3D cloud noise", layout: "auto",
    compute: { module, entryPoint: "generateNoise" } });
  const skyCompute = await device.createComputePipelineAsync({ label: "Atmospheric scattering and cloud ray marching", layout: "auto",
    compute: { module, entryPoint: "renderSky" } });
  const skyPipeline = await device.createRenderPipelineAsync({ label: "Sky composite", layout: "auto",
    vertex: { module, entryPoint: "skyVS" }, fragment: { module, entryPoint: "skyFS", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "always" } });
  const noiseGroup = device.createBindGroup({ layout: noisePipeline.getBindGroupLayout(0),
    entries: [{ binding: 7, resource: noise.createView() }] });
  const initialize = device.createCommandEncoder();
  const pass = initialize.beginComputePass({ label: "Initialize cloud noise volume" });
  pass.setPipeline(noisePipeline); pass.setBindGroup(0, noiseGroup); pass.dispatchWorkgroups(16,16,16); pass.end();
  device.queue.submit([initialize.finish()]);

  const sun = vec3.normalize(vec3.create(-0.55, 0.65, -0.45));
  const center = vec3.create(width * 0.5, 50, depth * 0.5);
  const radius = Math.max(180, extent * 0.78);
  const view = mat4.lookAt(vec3.addScaled(center, sun, radius * 2.5), center, [0,1,0]);
  const light = mat4.mul(mat4.ortho(-radius,radius,-radius,radius,1,radius*6), view);
  const uniforms = new Float32Array(48);
  uniforms.set(light, 16);
  uniforms.set([sun[0],sun[1],sun[2],0],36);
  let skyTextures: GPUTexture[] = [];
  let computeGroups: GPUBindGroup[] = [];
  let renderGroups: GPUBindGroup[] = [];
  let skyWidth = 0, skyHeight = 0;
  let current = 0, frame = 0;
  let historyReady = false;
  const previousViewProjection = new Float32Array(16);

  return {
    buffer,
    shadowView,
    surfaceEntries(camera: GPUBuffer): GPUBindGroupEntry[] {
      return [{ binding: 0, resource: { buffer: camera } }, { binding: 1, resource: { buffer } },
        { binding: 2, resource: shadowView }, { binding: 3, resource: comparison }];
    },
    update(viewProjection: Float32Array, eye: readonly number[] | Float32Array, time: number, widthPixels: number, heightPixels: number) {
      const nextWidth = Math.max(1, Math.min(768, Math.ceil(widthPixels / 3)));
      const nextHeight = Math.max(1, Math.ceil(heightPixels * nextWidth / widthPixels));
      const resized = nextWidth !== skyWidth || nextHeight !== skyHeight;
      const stationary = previousViewProjection.every((value,index) => Math.abs(value-viewProjection[index]) < 0.000001);
      uniforms.set(mat4.inverse(viewProjection),0);
      uniforms.set([eye[0],eye[1],eye[2],stationary && historyReady && !resized ? 0.82 : 0],32);
      uniforms.set([time, Math.max(650,extent*0.6), Math.max(320,extent*0.12),frame++],40);
      uniforms.set([widthPixels,heightPixels,extent,0.85],44);
      previousViewProjection.set(viewProjection);
      device.queue.writeBuffer(buffer,0,uniforms);
      if (!resized) return;
      skyTextures.forEach(texture => texture.destroy());
      skyWidth = nextWidth; skyHeight = nextHeight;
      historyReady = false;
      skyTextures = [0,1].map(index => device.createTexture({ label: `Atmosphere history ${index}`,
        size: [skyWidth,skyHeight], format: "rgba16float",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
      const views = skyTextures.map(texture => texture.createView());
      computeGroups = views.map((view,index) => device.createBindGroup({ layout: skyCompute.getBindGroupLayout(0), entries: [
        { binding: 1, resource: { buffer } }, { binding: 4, resource: view },
        { binding: 6, resource: linear }, { binding: 8, resource: noise.createView() },
        { binding: 9, resource: noiseSampler }, { binding: 10, resource: views[1-index] }] }));
      renderGroups = views.map(view => device.createBindGroup({ layout: skyPipeline.getBindGroupLayout(0), entries: [
        { binding: 1, resource: { buffer } }, { binding: 5, resource: view }, { binding: 6, resource: linear }] }));
    },
    encode(encoder: GPUCommandEncoder) {
      current = 1-current;
      const pass = encoder.beginComputePass({ label: "Sky and clouds" });
      pass.setPipeline(skyCompute); pass.setBindGroup(0,computeGroups[current]);
      pass.dispatchWorkgroups(Math.ceil(skyWidth/8),Math.ceil(skyHeight/8)); pass.end();
      historyReady = true;
    },
    draw(pass: GPURenderPassEncoder) {
      pass.setPipeline(skyPipeline); pass.setBindGroup(0,renderGroups[current]); pass.draw(3);
    },
    destroy() { skyTextures.forEach(texture => texture.destroy()); noise.destroy(); shadow.destroy(); buffer.destroy(); },
  };
}

export type RenderEnvironment = Awaited<ReturnType<typeof createEnvironment>>;
