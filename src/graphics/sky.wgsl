@group(0) @binding(4) var skyOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var skyImage: texture_2d<f32>;
@group(0) @binding(6) var skySampler: sampler;
@group(0) @binding(7) var noiseOutput: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(8) var cloudNoise: texture_3d<f32>;
@group(0) @binding(9) var noiseSampler: sampler;
@group(0) @binding(10) var skyHistory: texture_2d<f32>;

fn hash3(p: vec3u) -> f32 {
  var x = (p.x * 1597334677u) ^ (p.y * 3812015801u) ^ (p.z * 2798796415u);
  x = (x ^ (x >> 16u)) * 2246822519u;
  return f32((x ^ (x >> 13u)) & 0xffffffu) / 16777216.0;
}
fn noise3(p: vec3f) -> f32 {
  let cell = vec3u(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = mix(hash3(cell & vec3u(7)), hash3((cell + vec3u(1,0,0)) & vec3u(7)), u.x);
  let b = mix(hash3((cell + vec3u(0,1,0)) & vec3u(7)), hash3((cell + vec3u(1,1,0)) & vec3u(7)), u.x);
  let c = mix(hash3((cell + vec3u(0,0,1)) & vec3u(7)), hash3((cell + vec3u(1,0,1)) & vec3u(7)), u.x);
  let d = mix(hash3((cell + vec3u(0,1,1)) & vec3u(7)), hash3((cell + vec3u(1,1,1)) & vec3u(7)), u.x);
  return mix(mix(a,b,u.y), mix(c,d,u.y), u.z);
}

@compute @workgroup_size(4,4,4)
fn generateNoise(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= vec3u(64))) { return; }
  let p = vec3f(id) / 64.0 * 8.0;
  let broad = noise3(p) * 0.64 + noise3(p * 2.0) * 0.25 + noise3(p * 4.0) * 0.11;
  textureStore(noiseOutput, vec3i(id), vec4f(broad, noise3(p * 4.0), noise3(p * 2.0), 1));
}

fn atmosphericSky(direction: vec3f) -> vec3f {
  let earthRadius = 6360000.0;
  let atmosphereRadius = earthRadius + 80000.0;
  let origin = vec3f(0, earthRadius + max(2.0, environment.camera.y), 0);
  let b = dot(origin, direction);
  let c = dot(origin, origin) - atmosphereRadius * atmosphereRadius;
  var distance = -b + sqrt(max(0.0, b*b - c));
  let groundC = dot(origin,origin) - earthRadius*earthRadius;
  let groundD = b*b - groundC;
  var ground = false;
  if (groundD > 0.0 && b < 0.0) {
    distance = min(distance, -b - sqrt(groundD)); ground = true;
  }
  let betaR = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
  let betaM = vec3f(6.0e-6);
  let mu = dot(direction, environment.sun.xyz);
  let phaseR = 3.0 / (16.0 * 3.14159265) * (1.0 + mu*mu);
  let g = 0.76;
  let phaseM = (1.0 - g*g) / (4.0 * 3.14159265 * pow(1.0 + g*g - 2.0*g*mu, 1.5));
  let segment = distance / 12.0;
  var opticalR = 0.0;
  var opticalM = 0.0;
  var radiance = vec3f(0);
  for (var i = 0u; i < 12u; i++) {
    let position = origin + direction * ((f32(i) + 0.5) * segment);
    let height = max(0.0, length(position) - earthRadius);
    let densityR = exp(-height / 8000.0);
    let densityM = exp(-height / 1200.0);
    opticalR += densityR * segment;
    opticalM += densityM * segment;
    let sunR = densityR * 8000.0 / max(0.08, environment.sun.y);
    let sunM = densityM * 1200.0 / max(0.08, environment.sun.y);
    let transmittance = exp(-betaR * (opticalR + sunR) - betaM * (opticalM + sunM));
    radiance += transmittance * (betaR * densityR * phaseR + betaM * densityM * phaseM) * segment * 19.0;
  }
  let sunDisk = smoothstep(0.99994, 0.999985, mu) * vec3f(13,10,6);
  if (!ground) { radiance += sunDisk * exp(-betaR * opticalR - betaM * opticalM); }
  if (ground) { radiance += vec3f(0.18,0.23,0.15) * exp(-betaR * opticalR); }
  // Ambient fill approximates the multiple scattering omitted by this short integration.
  let ambient = mix(vec3f(0.48,0.62,0.80), vec3f(0.045,0.16,0.38), pow(max(direction.y,0.0),0.4));
  return select(mix(ambient, radiance, 0.35), radiance, ground);
}

fn cloudDensity(position: vec3f) -> f32 {
  let height = (position.y - environment.weather.y) / environment.weather.z;
  if (height <= 0.0 || height >= 1.0) { return 0.0; }
  let wind = vec3f(environment.weather.x * 0.00045, 0, environment.weather.x * 0.00018);
  let coordinate = position * 0.00019 + wind;
  let noise = textureSampleLevel(cloudNoise, noiseSampler, coordinate, 0.0);
  let vertical = smoothstep(0.0,0.16,height) * (1.0 - smoothstep(0.55,1.0,height));
  let shape = smoothstep(0.54,0.72,noise.r);
  let erosion = textureSampleLevel(cloudNoise, noiseSampler, coordinate * 3.0, 0.0).g;
  return max(0.0, shape - erosion * 0.10) * vertical;
}

@compute @workgroup_size(8,8)
fn renderSky(@builtin(global_invocation_id) id: vec3u) {
  let dimensions = textureDimensions(skyOutput);
  if (any(id.xy >= dimensions)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dimensions);
  let farPoint = environment.inverseViewProjection * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0001, 1.0);
  let direction = normalize(farPoint.xyz / farPoint.w - environment.camera.xyz);
  var sky = atmosphericSky(direction);
  if (direction.y > 0.001) {
    let base = environment.weather.y;
    let top = base + environment.weather.z;
    let start = max(0.0, (base - environment.camera.y) / direction.y);
    let end = min(80000.0, (top - environment.camera.y) / direction.y);
    if (end > start) {
      let step = (end - start) / 32.0;
      let jitter = hash3(vec3u(id.xy, u32(environment.weather.w)));
      var transmittance = 1.0;
      var light = vec3f(0);
      for (var i = 0u; i < 32u; i++) {
        let position = environment.camera.xyz + direction * (start + (f32(i) + jitter) * step);
        let density = cloudDensity(position);
        if (density > 0.002) {
          var sunDepth = 0.0;
          for (var j = 1u; j <= 4u; j++) {
            sunDepth += cloudDensity(position + environment.sun.xyz * f32(j) * 110.0) * 110.0;
          }
          let sunlight = exp(-sunDepth * 0.012);
          let scatter = vec3f(0.38,0.46,0.58) + vec3f(1.45,1.20,0.88) * sunlight;
          let opacity = 1.0 - exp(-density * step * 0.009);
          light += transmittance * opacity * scatter;
          transmittance *= 1.0 - opacity;
          if (transmittance < 0.015) { break; }
        }
      }
      let horizonFade = smoothstep(0.005,0.065,direction.y);
      sky = mix(sky, light + sky * transmittance, horizonFade);
    }
  }
  let history = textureSampleLevel(skyHistory, skySampler, uv, 0.0).rgb;
  textureStore(skyOutput, vec2i(id.xy), vec4f(mix(sky,history,environment.camera.w),1));
}

struct SkyVertex { @builtin(position) position: vec4f, @location(0) uv: vec2f }
@vertex
fn skyVS(@builtin(vertex_index) index: u32) -> SkyVertex {
  let coordinates = array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
  let p = coordinates[index];
  return SkyVertex(vec4f(p,0.999999,1), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@fragment
fn skyFS(input: SkyVertex) -> @location(0) vec4f {
  return vec4f(displayColor(textureSample(skyImage, skySampler, input.uv).rgb),1);
}
