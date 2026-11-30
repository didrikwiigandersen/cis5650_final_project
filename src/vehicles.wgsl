@group(0) @binding(4) var<storage, read> vehicles: array<VehicleRenderState>;
@group(0) @binding(5) var<storage, read> previousVehicles: array<VehicleRenderState>;
struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) worldPosition: vec3f,
  @location(1) @interpolate(flat) color: vec3f,
  @location(2) @interpolate(flat) emission: vec3f,
  @location(3) previous: vec4f,
}
@vertex fn vs(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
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
  let part = vehiclePart(vertexIndex / 36u, vehicle.dimensions.w == 1.0);
  let local = (corners[indices[vertexIndex % 36u]] * part.size + part.center) * vehicle.dimensions.xyz;
  let world = rotateYaw(local,vehicle.pose.w) + vehicle.pose.xyz;
  let old = previousVehicles[instanceIndex];
  let previousWorld = rotateYaw(local,old.pose.w) + old.pose.xyz;
  var color=part.color;
  if(vehicle.dimensions.w==0.0 && (vertexIndex/36u==0u || vertexIndex/36u==2u)) {
    let palette=array<vec3f,6>(vec3f(0.62,0.07,0.035),vec3f(0.045,0.13,0.27),vec3f(0.6,0.65,0.68),
      vec3f(0.82,0.78,0.67),vec3f(0.035,0.21,0.14),vec3f(0.15,0.055,0.11));
    color=palette[(instanceIndex*1664525u+1013904223u)%6u];
  }
  return VertexOutput(cameraFrame.current * vec4f(world,1),world,color,part.emission,
    cameraFrame.previous * vec4f(previousWorld,1));
}
@fragment fn fs(input: VertexOutput, @builtin(front_facing) front: bool) -> SurfaceOutput {
  var normal = normalize(cross(dpdy(input.worldPosition),dpdx(input.worldPosition)));
  if (!front) { normal = -normal; }
  return surfaceOutput(input.color,normal,0.42,input.emission,input.previous,input.worldPosition);
}
