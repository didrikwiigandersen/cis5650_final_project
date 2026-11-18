@group(0) @binding(0) var<uniform> viewProjection: mat4x4f;

struct BuildingOutput {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) @interpolate(flat) material: vec4f,
}
@vertex
fn vs(@location(0) position: vec3f, @location(1) normal: vec3f, @location(2) material: vec4f) -> BuildingOutput {
  return BuildingOutput(viewProjection * vec4f(position,1), position, normal, material);
}
@vertex
fn shadowVS(@location(0) position: vec3f) -> @builtin(position) vec4f {
  return environment.lightViewProjection * vec4f(position,1);
}
fn facadeRandom(p: vec2f) -> f32 {
  return fract(sin(dot(p,vec2f(127.1,311.7))) * 43758.5453);
}
@fragment
fn fs(input: BuildingOutput) -> @location(0) vec4f {
  let style = u32(input.material.x);
  let seed = input.material.y;
  let finish = input.material.z;
  let normal = normalize(input.normal);
  let palette = array<vec3f,6>(vec3f(0.29,0.40,0.46),vec3f(0.68,0.62,0.50),vec3f(0.42,0.20,0.13),
    vec3f(0.46,0.49,0.47),vec3f(0.65,0.57,0.40),vec3f(0.64,0.65,0.59));
  var albedo = palette[style] * mix(0.75,1.18,seed);
  var roughness = 0.85;
  var emission = vec3f(0);
  let side = abs(normal.y) < 0.5;
  let horizontal = select(input.world.x, input.world.z, abs(normal.x) > 0.5);
  let floorHeight = select(3.15,3.7,style == 0u);
  let grid = vec2f(horizontal / select(2.7,2.2,style == 0u), input.world.y / floorHeight);
  let cell = floor(grid);
  let local = fract(grid);
  let aa = max(fwidth(grid), vec2f(0.002));
  if (side && finish < 1.5) {
    let border = select(0.16,0.055,style == 0u);
    let paneX = smoothstep(border-aa.x,border+aa.x,local.x) * (1.0-smoothstep(1.0-border-aa.x,1.0-border+aa.x,local.x));
    let paneY = smoothstep(0.22-aa.y,0.22+aa.y,local.y) * (1.0-smoothstep(0.85-aa.y,0.85+aa.y,local.y));
    let pane = paneX * paneY;
    let room = facadeRandom(cell + vec2f(seed * 1000.0));
    let reflection = mix(vec3f(0.045,0.10,0.15),vec3f(0.40,0.60,0.73),0.35+0.4*room);
    let fresnel = pow(1.0 - abs(dot(normal, normalize(environment.camera.xyz-input.world))),5.0);
    let glazing = reflection * (0.5 + fresnel) + vec3f(0.06,0.07,0.08) * room;
    albedo = mix(albedo, glazing, pane);
    roughness = mix(0.85,0.13,pane);
    let occupied = smoothstep(0.87,0.9,room);
    emission = vec3f(1.0,0.62,0.24) * occupied * pane * 0.25;
    if (style == 2u) {
      let brick = vec2f(horizontal * 1.8 + f32(i32(floor(input.world.y*3.0)) & 1) * 0.5, input.world.y * 3.0);
      let mortar = step(0.92,fract(brick.x)) + step(0.87,fract(brick.y));
      albedo = mix(albedo,albedo*0.62,min(1.0,mortar)*(1.0-pane)*0.35);
    }
    if (style == 3u) {
      let corrugation = 0.88 + 0.12 * cos(horizontal * 9.0);
      let clerestory = smoothstep(input.material.w * 0.7, input.material.w * 0.78, input.world.y);
      albedo = mix(palette[3] * corrugation, glazing, pane * clerestory);
      let doorCell = fract(horizontal / 8.0);
      let door = step(0.12,doorCell) * (1.0-step(0.88,doorCell)) * (1.0-step(5.0,input.world.y));
      albedo = mix(albedo, vec3f(0.18,0.21,0.23) * (0.92+0.08*cos(input.world.y*14.0)), door);
    }
    if (style == 4u) {
      let pilaster = 1.0 - smoothstep(0.04,0.10,min(local.x,1.0-local.x));
      albedo = mix(albedo,vec3f(0.72,0.61,0.40),pilaster * 0.6);
    }
    let floorBand = 1.0 - smoothstep(0.025,0.065,local.y);
    albedo *= 1.0 - floorBand * 0.32;
  } else if (!side) {
    let roofTile = floor(input.world.xz / 1.4);
    albedo *= 0.62 + facadeRandom(roofTile) * 0.15;
    roughness = 0.95;
  }
  if (!side && finish > 0.5 && finish < 1.5) { albedo = vec3f(0.06,0.14,0.20); roughness = 0.15; }
  if (finish > 1.5) { albedo = mix(vec3f(0.16,0.19,0.21),vec3f(0.50,0.48,0.43),seed); roughness = 0.65; }
  let color = shadeSurface(input.world,normal,albedo,roughness) + emission;
  return vec4f(displayColor(color),1);
}
