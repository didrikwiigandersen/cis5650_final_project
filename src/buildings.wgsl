// Camera matrix
@group(0) @binding(0)
var<uniform> viewProjection: mat4x4f;

struct VertexOutput {
    @builtin(position) clipPosition: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) @interpolate(flat) style: u32,
}

@vertex
fn vs(
    @location(0) position: vec3f,
    @location(1) center: vec3f,
    @location(2) size: vec3f,
    @location(3) style: f32,
) -> VertexOutput {
    let worldPosition = center + position * size;
    return VertexOutput(
        viewProjection * vec4f(worldPosition, 1.0),
        worldPosition,
        u32(style),
    ); // returns clip spaceposition
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {

    // orientation via pixels
    let normal = normalize(cross(
        dpdx(input.worldPosition),
        dpdy(input.worldPosition),
    ));
    
    // Pick a color depending on style id
    let palette = array<vec3f, 4>(
        vec3f(0.65, 0.58, 0.48),
        vec3f(0.52, 0.59, 0.65),
        vec3f(0.68, 0.64, 0.57),
        vec3f(0.50, 0.46, 0.43),
    );

    let light = 0.55 + dot(abs(normal), vec3f(0.15, 0.35, 0.10));
    return vec4f(palette[input.style % 4u] * light, 1.0);
}