@group(0) @binding(0) var<uniform> viewProjection: mat4x4f;
@group(0) @binding(1) var<uniform> groundDensity: vec4f;

struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) groundPosition: vec2f,
  @location(1) worldHeight: f32,
}

@vertex
fn vs(@location(0) position: vec3f) -> VertexOutput {
  return VertexOutput(
    viewProjection * vec4f(position, 1.0),
    position.xz,
    position.y,
  );
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
  // TODO: Shading is simply down by world height for now. Might need to make this more robust
  if (input.worldHeight > 0.075) {
    return vec4f(0.95, 0.92, 0.75, 1.0);
  }

  if (input.worldHeight > 0.0) {
    return vec4f(0.19, 0.21, 0.23, 1.0);
  }

  //let tile = vec2i(floor(input.groundPosition / 5.0));
  //let shade = f32((tile.x + tile.y) & 1) * 0.06;
  //return vec4f(vec3f(0.34, 0.48, 0.30) + vec3f(shade), 1.0);

  let distanceFromCore = max(0.0, distance(input.groundPosition, groundDensity.xy) - groundDensity.z);
  let density = max(0.0, 1.0 - distanceFromCore / groundDensity.w);

  let outskirts = vec3f(0.34, 0.48, 0.30);
  let downtown = vec3f(0.20, 0.34, 0.18);
  let grass = mix(outskirts, downtown, density);

  let tile = vec2i(floor(input.groundPosition / 5.0));
  let checker = f32((tile.x + tile.y) & 1) * 0.035;

  return vec4f(grass + vec3f(checker), 1.0);
}
