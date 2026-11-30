fn facadeRandom(p: vec2f) -> f32 { return fract(sin(dot(p,vec2f(127.1,311.7))) * 43758.5453); }
fn windowRoomRadiance(room: f32) -> vec3f {
  let color=mix(vec3f(1,0.48,0.16),vec3f(0.65,0.80,1),smoothstep(0.90,1.0,room));
  return color*(1.5+room*2.0)*f32(room>0.64);
}
fn windowRadiance(world: vec3f, normal: vec3f, style: u32, seed: f32) -> vec3f {
  let horizontal = select(world.x,world.z,abs(normal.x) > 0.5);
  let grid = vec2f(horizontal / select(2.7,2.2,style == 0u),world.y / select(3.15,3.7,style == 0u));
  let room = facadeRandom(floor(grid) + vec2f(seed * 1000.0));
  let local = fract(grid); let border = select(0.16,0.055,style == 0u);
  let pane = f32(local.x > border && local.x < 1.0-border && local.y > 0.22 && local.y < 0.85);
  return windowRoomRadiance(room)*pane;
}
