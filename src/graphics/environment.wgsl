struct Environment {
  inverseViewProjection: mat4x4f,
  lightViewProjection: mat4x4f,
  camera: vec4f,
  sun: vec4f,
  weather: vec4f,
  viewport: vec4f,
}

@group(0) @binding(1) var<uniform> environment: Environment;
@group(0) @binding(2) var sunShadow: texture_depth_2d;
@group(0) @binding(3) var shadowSampler: sampler_comparison;

fn displayColor(radiance: vec3f) -> vec3f {
  let x = max(radiance, vec3f(0.0)) * environment.viewport.w;
  let mapped = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
  return pow(mapped, vec3f(1.0 / 2.2));
}

fn shadowVisibility(world: vec3f, normal: vec3f) -> f32 {
  let clip = environment.lightViewProjection * vec4f(world + normal * 0.12, 1.0);
  let uv = vec2f(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || clip.z <= 0.0 || clip.z >= 1.0) { return 1.0; }
  let texel = 1.0 / vec2f(textureDimensions(sunShadow));
  let bias = 0.00008 + 0.00015 * (1.0 - max(0.0, dot(normal, environment.sun.xyz)));
  var visibility = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      visibility += textureSampleCompareLevel(sunShadow, shadowSampler, uv + vec2f(f32(x), f32(y)) * texel, clip.z - bias);
    }
  }
  return visibility / 9.0;
}

fn shadeSurface(world: vec3f, normal: vec3f, albedo: vec3f, roughness: f32) -> vec3f {
  let view = normalize(environment.camera.xyz - world);
  let halfDirection = normalize(environment.sun.xyz + view);
  let diffuse = max(0.0, dot(normal, environment.sun.xyz));
  let visibility = shadowVisibility(world, normal);
  let ambient = mix(vec3f(0.11, 0.12, 0.10), vec3f(0.25, 0.32, 0.44), normal.y * 0.5 + 0.5);
  let specular = pow(max(0.0, dot(normal, halfDirection)), mix(100.0, 8.0, roughness)) * (1.0 - roughness);
  let direct = vec3f(1.65, 1.43, 1.15) * visibility;
  let color = albedo * (ambient + direct * diffuse) + direct * specular * 0.55;
  let distance = length(environment.camera.xyz - world);
  let fog = 1.0 - exp(-distance * 0.13 / max(1000.0, environment.viewport.z));
  return mix(color, vec3f(0.48, 0.60, 0.73), min(0.72, fog));
}
