struct Environment {
  inverseViewProjection: mat4x4f,
  camera: vec4f,
  sun: vec4f,
  weather: vec4f,
  viewport: vec4f,
}

@group(0) @binding(1) var<uniform> environment: Environment;
