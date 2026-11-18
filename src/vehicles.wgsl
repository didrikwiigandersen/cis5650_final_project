@group(0) @binding(0)
var<uniform> viewProjection: mat4x4f;

// Matches the existing, stable 32-byte simulation-to-render ABI.
struct VehicleRenderState {
  pose: vec4f,
  dimensions: vec4f,
}

@group(0) @binding(4)
var<storage, read> vehicles: array<VehicleRenderState>;

struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) worldPosition: vec3f,
  @location(1) @interpolate(flat) color: vec3f,
}

@vertex
fn vs(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOutput {
  let corners = array<vec3f, 8>(
    vec3f(-0.5, -0.5, -0.5), vec3f(0.5, -0.5, -0.5),
    vec3f(0.5, 0.5, -0.5), vec3f(-0.5, 0.5, -0.5),
    vec3f(-0.5, -0.5, 0.5), vec3f(0.5, -0.5, 0.5),
    vec3f(0.5, 0.5, 0.5), vec3f(-0.5, 0.5, 0.5),
  );
  let indices = array<u32, 36>(
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    3, 7, 6, 3, 6, 2, 0, 1, 5, 0, 5, 4,
  );
  let vehicle = vehicles[instanceIndex];
  let bus = vehicle.dimensions.w == 1.0;
  let bodyColor = select(vec3f(0.84, 0.19, 0.09), vec3f(0.97, 0.64, 0.08), bus);
  let part = vertexIndex / 36u;
  var size = vec3f(1.0, 0.50, 0.94);
  var center = vec3f(0.0, -0.16, 0.0);
  var color = bodyColor;
  if (bus) {
    size = vec3f(1.0, 0.62, 0.96);
    center = vec3f(0.0, -0.09, 0.0);
  }
  if (part == 1u) {
    // The offset car cabin and front windscreen make +X visibly the front.
    size = select(vec3f(0.54, 0.37, 0.80), vec3f(0.91, 0.31, 0.97), bus);
    center = select(vec3f(-0.07, 0.24, 0.0), vec3f(0.0, 0.25, 0.0), bus);
    color = vec3f(0.055, 0.16, 0.23);
  } else if (part == 2u) {
    size = select(vec3f(0.49, 0.08, 0.82), vec3f(0.94, 0.08, 0.98), bus);
    center = vec3f(select(-0.07, 0.0, bus), 0.46, 0.0);
  } else if (part == 3u || part == 4u) {
    size = vec3f(0.014, 0.13, 0.73);
    center = vec3f(select(-0.493, 0.493, part == 3u), -0.14, 0.0);
    color = select(vec3f(0.75, 0.025, 0.02), vec3f(1.0, 0.95, 0.70), part == 3u);
  } else if (part >= 5u) {
    let wheel = part - 5u;
    size = vec3f(select(0.145, 0.075, bus), 0.25, 0.15);
    center = vec3f(select(-0.31, 0.31, wheel >= 2u), -0.36,
      select(-0.425, 0.425, (wheel % 2u) == 1u));
    color = vec3f(0.035, 0.04, 0.045);
  }

  let local = (corners[indices[vertexIndex % 36u]] * size + center) * vehicle.dimensions.xyz;
  let c = cos(vehicle.pose.w);
  let s = sin(vehicle.pose.w);
  let rotated = vec3f(local.x * c - local.z * s, local.y, local.x * s + local.z * c);
  let worldPosition = rotated + vehicle.pose.xyz;
  return VertexOutput(viewProjection * vec4f(worldPosition, 1.0), worldPosition, color);
}

@fragment
fn fs(input: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  var normal = normalize(cross(dpdy(input.worldPosition), dpdx(input.worldPosition)));
  if (!front) { normal = -normal; }
  return vec4f(displayColor(shadeSurface(input.worldPosition, normal, input.color, 0.5)), 1.0);
}
