struct VehicleRenderState { pose: vec4f, dimensions: vec4f }
struct VehiclePart { center: vec3f, size: vec3f, color: vec3f, emission: vec3f }
fn vehiclePart(part: u32, bus: bool) -> VehiclePart {
  let body = select(vec3f(0.62, 0.07, 0.035), vec3f(0.92, 0.46, 0.045), bus);
  var p = VehiclePart(vec3f(0,-0.16,0), vec3f(1,0.50,0.94), body, vec3f(0));
  if (bus) { p.size = vec3f(1,0.62,0.96); p.center.y = -0.09; }
  if (part == 1u) {
    p.size = select(vec3f(0.54,0.37,0.80),vec3f(0.91,0.31,0.97),bus);
    p.center = select(vec3f(-0.07,0.24,0),vec3f(0,0.25,0),bus); p.color = vec3f(0.035,0.075,0.11);
  } else if (part == 2u) {
    p.size = select(vec3f(0.49,0.08,0.82),vec3f(0.94,0.08,0.98),bus);
    p.center = vec3f(select(-0.07,0.0,bus),0.46,0);
  } else if (part == 3u || part == 4u) {
    p.size = vec3f(0.014,0.13,0.73); p.center = vec3f(select(-0.493,0.493,part == 3u),-0.14,0);
    p.color = select(vec3f(0.6,0.01,0.005),vec3f(0.95,0.9,0.65),part == 3u);
    p.emission = select(vec3f(4,0.025,0.008),vec3f(12,10,6),part == 3u);
  } else if (part >= 5u) {
    let wheel = part - 5u; p.size = vec3f(select(0.145,0.075,bus),0.25,0.15);
    p.center = vec3f(select(-0.31,0.31,wheel >= 2u),-0.36,select(-0.425,0.425,wheel % 2u == 1u));
    p.color = vec3f(0.022,0.027,0.032);
  }
  return p;
}
fn rotateYaw(p: vec3f, yaw: f32) -> vec3f {
  let c = cos(yaw); let s = sin(yaw); return vec3f(p.x*c-p.z*s,p.y,p.x*s+p.z*c);
}
