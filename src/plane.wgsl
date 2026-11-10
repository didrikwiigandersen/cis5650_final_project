@group(0) @binding(0) var<uniform> viewProjection: mat4x4f;

struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) groundPosition: vec2f,
}

@vertex
fn vs(@location(0) position: vec3f) -> VertexOutput {
  return VertexOutput(viewProjection * vec4f(position, 1.0), position.xz);
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
  let tile = vec2i(floor(input.groundPosition / 5.0));
  let shade = f32((tile.x + tile.y) & 1) * 0.06;
  return vec4f(vec3f(0.34, 0.48, 0.30) + vec3f(shade), 1.0);
}
