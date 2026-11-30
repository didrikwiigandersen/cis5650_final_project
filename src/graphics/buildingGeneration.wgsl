struct GenerationParams {
  count: u32,
  blocks: u32,
  seed: u32,
  padding: u32,
  city: vec4f,
}
struct Lot { bounds: vec4f, dimensions: vec4f }
struct Vertex { position: vec4f, normal: vec4f, material: vec4f }
@group(0) @binding(0) var<uniform> params: GenerationParams;
@group(0) @binding(1) var<storage, read> lots: array<Lot>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(5) var<storage, read_write> blockOffsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(7) var<storage, read_write> drawArguments: array<u32>;
struct Primitive { center: vec4f, size: vec4f, material: vec4f }
@group(0) @binding(8) var<storage, read_write> primitives: array<Primitive>;
var<workgroup> scanValues: array<u32, 128>;

fn hash(value: u32) -> u32 {
  var x = value;
  x = (x ^ (x >> 16u)) * 0x7feb352du;
  x = (x ^ (x >> 15u)) * 0x846ca68bu;
  return x ^ (x >> 16u);
}
fn random(seed: u32) -> f32 { return f32(hash(seed) & 0xffffffu) / 16777216.0; }
fn buildingSeed(id: u32) -> u32 { return hash(id * 1664525u + params.seed); }
fn styleOf(id: u32) -> u32 { return hash(buildingSeed(id)) % 6u; }

@compute @workgroup_size(128)
fn classify(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.count) { return; }
  let style = styleOf(id.x);
  let partCounts = array<u32, 6>(6u, 8u, 7u, 8u, 9u, 12u);
  counts[id.x] = partCounts[style];
}

// Inclusive workgroup scan; all invocations participate, including the tail padding.
@compute @workgroup_size(128)
fn scanLots(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32,
  @builtin(workgroup_id) group: vec3u) {
  var count = 0u;
  if (id.x < params.count) { count = counts[id.x]; }
  scanValues[local] = count;
  workgroupBarrier();
  for (var stride = 1u; stride < 128u; stride *= 2u) {
    var previous = 0u;
    if (local >= stride) { previous = scanValues[local - stride]; }
    workgroupBarrier();
    scanValues[local] += previous;
    workgroupBarrier();
  }
  if (id.x < params.count) { offsets[id.x] = scanValues[local] - count; }
  if (local == 127u) { blockSums[group.x] = scanValues[local]; }
}

@compute @workgroup_size(128)
fn scanGroups(@builtin(local_invocation_index) local: u32) {
  var sum = 0u;
  if (local < params.blocks) { sum = blockSums[local]; }
  scanValues[local] = sum;
  workgroupBarrier();
  for (var stride = 1u; stride < 128u; stride *= 2u) {
    var previous = 0u;
    if (local >= stride) { previous = scanValues[local - stride]; }
    workgroupBarrier();
    scanValues[local] += previous;
    workgroupBarrier();
  }
  if (local < params.blocks) { blockOffsets[local] = scanValues[local] - sum; }
  if (local == 127u) {
    drawArguments[0] = scanValues[127] * 36u;
    drawArguments[1] = 1u;
    drawArguments[2] = 0u;
    drawArguments[3] = 0u;
  }
}

fn writeBox(start: u32, center: vec3f, size: vec3f, material: vec4f) {
  primitives[start / 36u] = Primitive(vec4f(center,0),vec4f(size,0),material);
  let normals = array<vec3f, 6>(vec3f(1,0,0), vec3f(-1,0,0), vec3f(0,1,0), vec3f(0,-1,0), vec3f(0,0,1), vec3f(0,0,-1));
  let axes = array<vec3f, 6>(vec3f(0,0,-1), vec3f(0,0,1), vec3f(1,0,0), vec3f(1,0,0), vec3f(1,0,0), vec3f(-1,0,0));
  let corners = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(1,1), vec2f(-1,-1), vec2f(1,1), vec2f(-1,1));
  for (var face = 0u; face < 6u; face++) {
    let normal = normals[face];
    let u = axes[face];
    let v = cross(normal, u);
    for (var corner = 0u; corner < 6u; corner++) {
      let local = (normal + u * corners[corner].x + v * corners[corner].y) * 0.5;
      vertices[start + face * 6u + corner] = Vertex(vec4f(center + local * size, 1), vec4f(normal, 0), material);
    }
  }
}

@compute @workgroup_size(64)
fn generate(@builtin(global_invocation_id) id: vec3u) {
  let index = id.x;
  if (index >= params.count) { return; }
  let lot = lots[index];
  let seed = buildingSeed(index);
  let style = styleOf(index);
  let distance = length((lot.bounds.xy - params.city.xy * 0.5) / max(params.city.xy, vec2f(1)));
  let downtown = exp(-distance * distance * 12.0);
  let randomHeight = random(seed + 1u);
  var height = 13.0 + randomHeight * randomHeight * 130.0 * (0.35 + downtown);
  if (style == 3u) { height = 9.0 + randomHeight * 13.0; }
  if (style == 2u) { height = 16.0 + randomHeight * 35.0; }
  let width = lot.dimensions.x;
  let depth = lot.dimensions.y;
  let first = (offsets[index] + blockOffsets[index / 128u]) * 36u;
  for (var part = 0u; part < counts[index]; part++) {
    var size = vec3f(width, height, depth);
    var center = vec3f(lot.bounds.x, height * 0.5, lot.bounds.y);
    var finish = 0.0;
    if (style == 0u) {
      if (part == 0u) { size.y = height * 0.16; center.y = size.y * 0.5; }
      if (part == 1u) { size *= vec3f(0.72,0.84,0.72); center.y = height * 0.58; finish = 1.0; }
      if (part == 2u) { size *= vec3f(0.55,0.12,0.55); center.y = height * 1.06; finish = 1.0; }
      if (part == 3u) { size *= vec3f(0.58,0.025,0.58); center.y = height * 1.13; finish = 2.0; }
      if (part == 4u) { size = vec3f(width * 0.16, 2.0, depth * 0.22); center.y = height * 1.16; finish = 2.0; }
      if (part == 5u) { size = vec3f(0.35, 8.0, 0.35); center.y = height * 1.16 + 5.0; finish = 2.0; }
    } else if (style == 1u) {
      if (part < 4u) {
        let taper = 1.0 - f32(part) * 0.17;
        size = vec3f(width * taper, height * 0.25, depth * taper);
        center.y = (f32(part) + 0.5) * height * 0.25;
      } else if (part < 7u) {
        let level = f32(part - 3u);
        size = vec3f(width * (1.0 - level * 0.17), 0.65, depth * (1.0 - level * 0.17));
        center.y = level * height * 0.25; finish = 2.0;
      } else { size = vec3f(width * 0.25, 2.5, depth * 0.22); center.y = height + 1.25; finish = 2.0; }
    } else if (style == 2u) {
      if (part == 0u) { size.z *= 0.42; center.z -= depth * 0.29; }
      if (part == 1u) { size *= vec3f(0.4,0.73,1.0); center.x -= width * 0.3; center.y = size.y * 0.5; }
      if (part >= 2u && part < 5u) {
        size = vec3f(width, 0.5, depth * 0.44); center.z -= depth * 0.28;
        center.y = height * f32(part - 1u) / 3.0; finish = 2.0;
      }
      if (part == 5u) { size = vec3f(3.5, 3.5, 3.5); center += vec3f(-width * 0.27, height * 0.24, depth * 0.2); finish = 2.0; }
      if (part == 6u) { size = vec3f(width * 0.18, 1.5, depth * 0.16); center = vec3f(lot.bounds.x, height + 0.75, lot.bounds.y - depth * 0.25); finish = 2.0; }
    } else if (style == 3u) {
      if (part == 1u) { size = vec3f(width, 0.7, depth); center.y = height + 0.35; finish = 2.0; }
      if (part >= 2u && part < 5u) {
        size = vec3f(width * 0.18, 1.2, depth * 0.6);
        center = vec3f(lot.bounds.x + (f32(part) - 3.0) * width * 0.28, height + 1.3, lot.bounds.y); finish = 1.0;
      }
      if (part >= 5u) {
        size = vec3f(width * 0.15, 1.8, depth * 0.12);
        center = vec3f(lot.bounds.x + (f32(part) - 6.0) * width * 0.25, height + 1.6, lot.bounds.y + depth * 0.3); finish = 2.0;
      }
    } else if (style == 4u) {
      if (part < 4u) {
        let taper = 1.0 - f32(part) * 0.19;
        size = vec3f(width * taper, height * 0.25, depth * taper);
        center.y = (f32(part) + 0.5) * height * 0.25;
      } else if (part < 8u) {
        let level = f32(part - 4u);
        size = vec3f(width * (1.0 - level * 0.19), 0.65, depth * (1.0 - level * 0.19));
        center.y = (level + 1.0) * height * 0.25; finish = 2.0;
      } else { size = vec3f(width * 0.12, height * 0.2, depth * 0.12); center.y = height * 1.1; finish = 2.0; }
    } else {
      if (part == 0u) { size.x *= 0.74; }
      if (part >= 1u && part < 10u) {
        size = vec3f(width * 0.94, 0.5, depth * 0.98);
        center.y = height * f32(part) / 10.0; finish = 2.0;
      }
      if (part == 10u) { size = vec3f(width * 0.8, 0.6, depth); center.y = height + 0.3; finish = 2.0; }
      if (part == 11u) { size = vec3f(width * 0.25, 2.5, depth * 0.22); center.y = height + 1.8; finish = 2.0; }
    }
    writeBox(first + part * 36u, center, size, vec4f(f32(style), random(seed + 2u), finish, height));
  }
}
