import surface from "./surface.wgsl?raw";
export const surfaceShader = surface;
export const surfaceTargets: GPUColorTargetState[] = Array.from({ length: 4 }, () => ({ format: "rgba16float" }));
