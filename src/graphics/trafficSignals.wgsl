struct SignalInstance {
  pose: vec3f, // x/z and incoming yaw
  packedApproach: u32, // destination node and approach axis
}
struct SignalUniforms {
  clock: vec4f,
  state: array<vec4u, SIGNAL_LOOKUP_VECTORS>,
}
@group(0) @binding(1) var<storage, read> signals: array<SignalInstance>;
@group(0) @binding(2) var<uniform> signalUniforms: SignalUniforms;

struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) @interpolate(flat) color: vec3f,
  @location(1) world: vec3f,
  @location(2) @interpolate(flat) emission: vec3f,
  @location(3) previous: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) vertexIndex: u32,
      @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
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
  let signal = signals[instanceIndex];
  let part = vertexIndex / 36u;
  var size = vec3f(0.14, 2.65, 0.14);
  var center = vec3f(0.0, 1.325, 0.0);
  var color = vec3f(0.12, 0.15, 0.17);
  var emission = vec3f(0);
  if (part == 1u) {
    size = vec3f(0.35, 1.2, 0.54);
    center = vec3f(0.0, 2.9, 0.0);
    color = vec3f(0.035, 0.045, 0.055);
  } else if (part >= 2u) {
    let lamp = part - 2u;
    size = vec3f(0.38, 0.25, 0.35);
    center = vec3f(0.0, 3.27 - f32(lamp) * 0.36, 0.0);
    let junctionId = signal.packedApproach >> 1u;
    var encodedPhase = 0u;
    if (junctionId / 4u < SIGNAL_LOOKUP_VECTORS) {
      encodedPhase = signalUniforms.state[junctionId / 4u][junctionId % 4u];
    }
    let activeLamp = signalLamp(signal.packedApproach & 1u, signalUniforms.clock.x, encodedPhase);
    let lampColor = array<vec3f, 3>(vec3f(1.0, 0.08, 0.035),
      vec3f(1.0, 0.68, 0.04), vec3f(0.08, 1.0, 0.34));
    color = lampColor[lamp] * select(0.075, 1.0, activeLamp == lamp);
    emission = color * select(0.0, 5.0, activeLamp == lamp);
  }
  let local = corners[indices[vertexIndex % 36u]] * size + center;
  let c = cos(signal.pose.z);
  let s = sin(signal.pose.z);
  let position = vec3f(local.x * c - local.z * s + signal.pose.x,
    local.y, local.x * s + local.z * c + signal.pose.y);
  return VertexOutput(cameraFrame.current * vec4f(position, 1.0), color, position, emission, cameraFrame.previous * vec4f(position,1));
}

@fragment
fn fs(input: VertexOutput, @builtin(front_facing) front: bool) -> SurfaceOutput {
  var normal = normalize(cross(dpdy(input.world),dpdx(input.world)));
  if (!front) { normal = -normal; }
  return surfaceOutput(input.color,normal,0.6,input.emission,input.previous,input.world);
}
