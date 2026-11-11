@group(0) @binding(0)
var<uniform> viewProjection: mat4x4f;

struct VehicleRenderState {
  pose: vec4f,
  dimensions: vec4f,
}

@group(0) @binding(1)
var<storage, read> vehicles: array<VehicleRenderState>;

struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) worldPosition: vec3f,
  @location(1) @interpolate(flat) vehicleType: u32,
}

@vertex
fn vs(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOutput {

  let corners = array<vec3f, 8>(
    vec3f(-0.5, -0.5, -0.5),
    vec3f( 0.5, -0.5, -0.5),
    vec3f( 0.5,  0.5, -0.5),
    vec3f(-0.5,  0.5, -0.5),
    vec3f(-0.5, -0.5,  0.5),
    vec3f( 0.5, -0.5,  0.5),
    vec3f( 0.5,  0.5,  0.5),
    vec3f(-0.5,  0.5,  0.5),
  );

  let indices = array<u32, 36>(
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 4, 7, 0, 7, 3,
    1, 2, 6, 1, 6, 5,
    3, 7, 6, 3, 6, 2,
    0, 1, 5, 0, 5, 4,
  );

  let vehicle = vehicles[instanceIndex];
  let local = corners[indices[vertexIndex]] * vehicle.dimensions.xyz;

  // Rotate vehicle to head forawrd
  let c = cos(vehicle.pose.w);
  let s = sin(vehicle.pose.w);
  let rotated = vec3f(
    local.x * c - local.z * s,
    local.y,
    local.x * s + local.z * c,
  );

  // move into city and apply camera
  let worldPosition = rotated + vehicle.pose.xyz;

  return VertexOutput(
    viewProjection * vec4f(worldPosition, 1.0),
    worldPosition,
    u32(vehicle.dimensions.w),
  );
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
  let normal = normalize(cross(
    dpdx(input.worldPosition),
    dpdy(input.worldPosition),
  ));

  let light = 0.55 + dot(abs(normal), vec3f(0.15, 0.35, 0.10));

  // Car vs bus shading
  let color = select(
    vec3f(0.90, 0.22, 0.12),
    vec3f(0.95, 0.72, 0.12),
    input.vehicleType == 1u,
  );

  return vec4f(color * light, 1.0);
}