@group(0) @binding(1) var<storage,read> fixtures: array<StreetFixture>;
@group(0) @binding(2) var<storage,read> walks: array<vec4f>;
struct StreetVertex {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) emission: vec3f,
  @location(3) previous: vec4f,
}
fn boxCorner(vertex: u32) -> vec3f {
  let corners = array<vec3f,8>(vec3f(-1,-1,-1),vec3f(1,-1,-1),vec3f(1,1,-1),vec3f(-1,1,-1),
    vec3f(-1,-1,1),vec3f(1,-1,1),vec3f(1,1,1),vec3f(-1,1,1));
  let indices = array<u32,36>(0,2,1,0,3,2,4,5,6,4,6,7,0,4,7,0,7,3,1,2,6,1,6,5,3,7,6,3,6,2,0,1,5,0,5,4);
  return corners[indices[vertex%36u]] * 0.5;
}
@vertex fn fixtureVS(@builtin(vertex_index) vertex: u32,@builtin(instance_index) instance: u32) -> StreetVertex {
  let road = fixtures[instance].road;
  let part = fixturePart(vertex/36u,road);
  let world = fixtureCenter(road) + rotateYaw(part.center + boxCorner(vertex)*part.size,road.z);
  return StreetVertex(cameraFrame.current*vec4f(world,1),world,part.color,part.emission,cameraFrame.previous*vec4f(world,1));
}
@vertex fn walkVS(@builtin(vertex_index) vertex: u32,@builtin(instance_index) instance: u32) -> StreetVertex {
  let a = walks[instance*2u]; let b = walks[instance*2u+1u];
  let part = vertex/36u; let side = select(-1.0,1.0,part>=2u);
  let curb = part%2u == 0u;
  let size = vec3f(b.x,select(0.15,0.22,curb),select(1.5,0.18,curb));
  let center = vec3f(0,size.y*0.5,side*(a.w+select(0.95,0.18,curb)));
  let world = vec3f(a.x,0,a.y)+rotateYaw(center+boxCorner(vertex)*size,a.z);
  let color = select(vec3f(0.27,0.28,0.26),vec3f(0.48,0.48,0.43),curb);
  return StreetVertex(cameraFrame.current*vec4f(world,1),world,color,vec3f(0),cameraFrame.previous*vec4f(world,1));
}
@fragment fn streetFS(input: StreetVertex,@builtin(front_facing) front: bool) -> SurfaceOutput {
  var normal = normalize(cross(dpdy(input.world),dpdx(input.world)));
  if (!front) { normal = -normal; }
  let joints = f32(fract(input.world.x/1.6)>0.975 || fract(input.world.z/1.6)>0.975);
  return surfaceOutput(input.color*(1.0-0.13*joints),normal,0.8,input.emission,input.previous,input.world);
}
