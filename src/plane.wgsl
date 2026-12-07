struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) road: vec4f,
  @location(2) previous: vec4f,
}
@vertex fn vs(@location(0) position: vec3f, @location(1) road: vec4f, @builtin(vertex_index) index: u32) -> VertexOutput {
  var world = position;
  if (index < 6u) {
    let corners = array<vec2f,6>(vec2f(-1,-1),vec2f(-1,1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(1,-1));
    let ground = environment.camera.xz + corners[index] * 50000.0;
    world = vec3f(ground.x,0,ground.y);
  }
  return VertexOutput(cameraFrame.current * vec4f(world,1),world,road,cameraFrame.previous * vec4f(world,1));
}
@fragment fn fs(input: VertexOutput) -> SurfaceOutput {
  var albedo = vec3f(0.13,0.145,0.14);
  var roughness = 0.95;
  let roadAA = max(fwidth(input.road.y),0.025);
  if (input.road.w < 0.0) { albedo = vec3f(0.08,0.22,0.09); }
  else if (input.world.y > 0.075) { albedo = vec3f(0.65,0.63,0.46); }
  else if (input.world.y > 0.0) {
    albedo = vec3f(0.055,0.066,0.08); roughness = 0.68;
    let along = input.road.x; let across = input.road.y; let halfWidth = input.road.z;
    let endDistance = min(along,input.road.w-along);
    let stopDistance = environment.viewport.w;
    let aa = roadAA;
    let centerLine = (1.0-smoothstep(0.035,0.035+aa,abs(across))) * f32(fract(along/9.0) < 0.5 && endDistance > stopDistance+1.0);
    let edgeLine = (1.0-smoothstep(0.045,0.045+aa,abs(abs(across)-(halfWidth-0.2)))) * f32(endDistance > stopDistance);
    let crossing = f32(endDistance > stopDistance-3.8 && endDistance < stopDistance-1.1 && abs(across) < halfWidth-0.35) *
      (1.0-smoothstep(0.28,0.28+aa,abs(fract(across/1.1)-0.5)));
    let incoming = select(select((across < 0.0),(across > 0.0),(along < input.road.w*0.5)),(along > input.road.w*0.5),(halfWidth < 2.0));
    let stopLine = f32(endDistance > stopDistance && endDistance < stopDistance+0.3 && incoming);
    albedo = mix(albedo,vec3f(0.72,0.72,0.66),max(max(edgeLine,crossing),stopLine));
    albedo = mix(albedo,vec3f(0.72,0.52,0.14),centerLine);
  }
  return surfaceOutput(albedo,vec3f(0,1,0),roughness,vec3f(0),input.previous,input.world);
}
