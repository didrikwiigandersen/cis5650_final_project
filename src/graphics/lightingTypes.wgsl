struct LightingFrame {
  inverseViewProjection: mat4x4f,
  previousViewProjection: mat4x4f,
  camera: vec4f,
  sun: vec4f,
  sunColor: vec4f,
  ambient: vec4f,
  size: vec4u,
  counts: vec4u,
  grid: vec4f,
  options: vec4f,
}
struct Light { position: vec4f, direction: vec4f, color: vec4f, axisU: vec4f, axisV: vec4f }
struct Reservoir { light: u32, m: f32, sum: f32, pHat: f32, uv: vec2f, padding: vec2f }
struct Primitive { center: vec4f, size: vec4f, material: vec4f }
struct BvhNode { lo: vec4f, hi: vec4f, links: vec4u }
fn hash32(value: u32) -> u32 {
  var x=value;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn randomFloat(state: ptr<function,u32>) -> f32 { *state=hash32(*state+0x9e3779b9u);return f32(*state&0xffffffu)/16777216.0; }
fn worldFromUV(uv: vec2f,depth: f32,frame: LightingFrame) -> vec3f {
  let p=frame.inverseViewProjection*vec4f(uv.x*2.0-1.0,1.0-uv.y*2.0,depth,1);
  return p.xyz/p.w;
}
fn reservoirCount(frame: LightingFrame) -> u32 { return max(1u,u32(frame.options.z)); }
// Match previous surface samples by projection; gathered points can be off-centre.
fn historyPixel(motion: vec4f, normal: vec3f, surfaces: texture_2d<f32>, normals: texture_2d<f32>, frame: LightingFrame) -> vec2i {
  if(frame.size.w==0u || motion.w==0.0 || any(motion.xy<vec2f(0)) || any(motion.xy>=vec2f(1))){return vec2i(-1);}
  let centre=vec2i(motion.xy*vec2f(frame.size.xy));
  var best=vec2i(-1);var score=1e20;
  for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
    let pixel=centre+vec2i(x,y);
    if(any(pixel<vec2i(0)) || any(pixel>=vec2i(frame.size.xy))){continue;}
    let old=textureLoad(surfaces,pixel,0);
    if(old.w==0.0 || dot(normal,textureLoad(normals,pixel,0).xyz)<0.94){continue;}
    let depthError=abs(old.w-motion.z)/max(abs(motion.z),0.0004);
    if(depthError>0.005){continue;}
    let clip=frame.previousViewProjection*vec4f(old.xyz,1);
    if(clip.w<=0.0){continue;}
    let uv=vec2f(clip.x,-clip.y)*0.5/clip.w+0.5;
    let delta=(uv-motion.xy)*vec2f(frame.size.xy);
    let candidate=dot(delta,delta)+depthError*depthError*400.0;
    if(candidate<score){score=candidate;best=pixel;}
  }}
  return select(vec2i(-1),best,score<1.5);
}
fn gatheredHistoryPixel(motion: vec4f, frame: LightingFrame) -> vec2i {
  if(frame.size.w==0u || motion.w<1.0){return vec2i(-1);}
  let index=u32(motion.w)-1u;
  return vec2i(i32(index%frame.size.x),i32(index/frame.size.x));
}
fn cellFor(position: vec3f,frame: LightingFrame) -> vec2i { return vec2i(floor(position.xz/frame.grid.x)); }
fn cellIndex(cell: vec2i,frame: LightingFrame) -> u32 {
  if(any(cell<vec2i(0)) || any(cell>=vec2i(frame.grid.yz))) {return 0xffffffffu;}
  return u32(cell.y)*u32(frame.grid.y)+u32(cell.x);
}
fn lightPoint(light: Light,uv: vec2f) -> vec3f {
  return light.position.xyz + light.axisU.xyz*((uv.x-0.5)*light.axisU.w) + light.axisV.xyz*((uv.y-0.5)*light.axisV.w);
}
fn lightContribution(light: Light,uv: vec2f,world: vec3f,normal: vec3f,albedo: vec3f,roughness: f32,eye: vec3f) -> vec3f {
  let point=lightPoint(light,uv);let offset=point-world;let distanceSquared=max(dot(offset,offset),0.1);
  let direction=offset*inverseSqrt(distanceSquared);let cosine=max(0.0,dot(normal,direction));
  if(cosine<=0.0) {return vec3f(0);}
  let kind=u32(light.direction.w);var energy=light.color.rgb;
  var attenuation=1.0/(distanceSquared+1.0);
  if(kind==3u) {
    energy*=windowRadiance(point,light.direction.xyz,u32(light.position.w),light.color.w);
    attenuation*=max(0.0,dot(light.direction.xyz,-direction))*light.axisU.w*light.axisV.w;
  } else if(kind==1u || kind==2u) {
    attenuation*=smoothstep(select(0.65,0.87,kind==1u),select(0.88,0.97,kind==1u),dot(light.direction.xyz,-direction));
  } else { attenuation*=max(0.0,dot(light.direction.xyz,-direction)); }
  let halfway=normalize(direction+normalize(eye-world));
  let specular=pow(max(dot(normal,halfway),0.0),mix(90.0,5.0,roughness))*(1.0-roughness)*0.12;
  return energy*attenuation*(albedo*cosine/3.14159265+vec3f(specular));
}
fn luminance(color: vec3f) -> f32 { return dot(color,vec3f(0.2126,0.7152,0.0722)); }
