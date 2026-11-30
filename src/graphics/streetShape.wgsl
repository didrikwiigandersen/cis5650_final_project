struct StreetFixture { road: vec4f }
fn fixtureCenter(road: vec4f) -> vec3f {
  return vec3f(road.x,0,road.y) + rotateYaw(vec3f(0,0,road.w),road.z);
}
fn fixturePart(part: u32, road: vec4f) -> VehiclePart {
  let side = sign(road.w);
  var p = VehiclePart(vec3f(0,3.8,0),vec3f(0.13,7.6,0.13),vec3f(0.055,0.075,0.09),vec3f(0));
  if (part == 1u) { p.center = vec3f(0,7.5,-side*0.7); p.size = vec3f(0.14,0.14,1.4); }
  if (part >= 2u) {
    p.center = vec3f(0,7.48,-side*1.35); p.size = vec3f(0.6,0.18,1.1);
    if (part == 3u) { p.center.y -= 0.11; p.size = vec3f(0.46,0.025,0.88); p.emission = vec3f(16,10,4.6); }
  }
  return p;
}
