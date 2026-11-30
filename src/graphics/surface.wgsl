struct CameraFrame { current: mat4x4f, previous: mat4x4f }
@group(0) @binding(0) var<uniform> cameraFrame: CameraFrame;
struct SurfaceOutput {
  @location(0) albedo: vec4f,
  @location(1) normal: vec4f,
  @location(2) emission: vec4f,
  @location(3) motion: vec4f,
}
fn surfaceOutput(albedo: vec3f, normal: vec3f, roughness: f32, emission: vec3f, previous: vec4f, world: vec3f) -> SurfaceOutput {
  let valid = previous.w > 0.0;
  let clip = previous.xyz / max(previous.w, 0.00001);
  let current = cameraFrame.current * vec4f(world,1);
  let currentClip = current.xyz / max(current.w,0.00001);
  let velocity = vec2f(clip.x-currentClip.x,currentClip.y-clip.y)*0.5;
  return SurfaceOutput(vec4f(albedo, roughness), vec4f(normalize(normal), 1), vec4f(emission, 1),
    vec4f(velocity, clip.z, select(0.0, 1.0, valid)));
}
