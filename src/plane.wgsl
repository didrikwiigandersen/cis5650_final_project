@group(0) @binding(0) var<uniform> viewProjection: mat4x4f;
struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) world: vec3f,
}
@vertex
fn vs(@location(0) position: vec3f, @builtin(vertex_index) index: u32) -> VertexOutput {
  var world = position;
  if (index < 6u) {
    let corners = array<vec2f,6>(vec2f(-1,-1),vec2f(-1,1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(1,-1));
    let ground = environment.camera.xz + corners[index] * 50000.0;
    world = vec3f(ground.x,0,ground.y);
  }
  return VertexOutput(viewProjection * vec4f(world,1), world);
}
@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
  let grain = fract(sin(dot(floor(input.world.xz * 3.0),vec2f(12.9898,78.233))) * 43758.5453);
  var albedo = vec3f(0.16,0.23,0.13) * (0.95 + grain * 0.1);
  if (input.world.y > 0.075) { albedo = vec3f(0.85,0.84,0.68); }
  else if (input.world.y > 0.0) { albedo = vec3f(0.10,0.115,0.13) * (0.94 + grain * 0.12); }
  return vec4f(displayColor(shadeSurface(input.world,vec3f(0,1,0),albedo,0.95)),1);
}
