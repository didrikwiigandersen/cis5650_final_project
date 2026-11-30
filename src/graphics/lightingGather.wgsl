@group(0) @binding(0) var<uniform> frame: LightingFrame;
@group(0) @binding(1) var albedoImage: texture_2d<f32>;
@group(0) @binding(2) var normalImage: texture_2d<f32>;
@group(0) @binding(3) var depthImage: texture_depth_2d;
@group(0) @binding(4) var motionImage: texture_2d<f32>;
@group(0) @binding(5) var surfaceOutput: texture_storage_2d<rgba32float,write>;
@group(0) @binding(6) var normalOutput: texture_storage_2d<rgba16float,write>;
@group(0) @binding(7) var motionOutput: texture_storage_2d<rgba32float,write>;
@group(0) @binding(8) var previousSurface: texture_2d<f32>;
@group(0) @binding(9) var previousNormal: texture_2d<f32>;

// Keep the nearest surface in the footprint. Lighting uses its actual world
// position, not the centre of a low-resolution pixel across a silhouette.
@compute @workgroup_size(8,8)
fn gather(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)){return;}
  let nativeSize=textureDimensions(depthImage);
  let centre=(vec2f(id.xy)+0.5)*vec2f(nativeSize)/vec2f(frame.size.xy);
  let radius=max(vec2f(0.5),vec2f(nativeSize)/vec2f(frame.size.xy)*0.42);
  let offsets=array<vec2f,5>(vec2f(0),vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,1));
  var chosen=clamp(vec2i(centre),vec2i(0),vec2i(nativeSize)-1);
  var nearest=textureLoad(depthImage,chosen,0);
  for(var i=1u;i<5u;i++){
    let pixel=clamp(vec2i(centre+offsets[i]*radius),vec2i(0),vec2i(nativeSize)-1);
    let depth=textureLoad(depthImage,pixel,0);
    if(depth>nearest){nearest=depth;chosen=pixel;}
  }
  if(nearest==0.0){
    textureStore(surfaceOutput,vec2i(id.xy),vec4f(0));
    textureStore(normalOutput,vec2i(id.xy),vec4f(0));
    textureStore(motionOutput,vec2i(id.xy),vec4f(0));return;
  }
  let uv=(vec2f(chosen)+0.5)/vec2f(nativeSize);
  let world=worldFromUV(uv,nearest,frame);
  let normal=textureLoad(normalImage,chosen,0).xyz;
  let roughness=textureLoad(albedoImage,chosen,0).a;
  textureStore(surfaceOutput,vec2i(id.xy),vec4f(world,nearest));
  textureStore(normalOutput,vec2i(id.xy),vec4f(normal,roughness));
  let nativeMotion=textureLoad(motionImage,chosen,0);
  let motion=vec4f(uv+nativeMotion.xy,nativeMotion.zw);
  var previous=vec2i(-1);
  let sameSurface=textureLoad(previousSurface,vec2i(id.xy),0);
  if(frame.size.w>0u && sameSurface.w>0.0 && distance(sameSurface.xyz,world)<0.002 &&
     dot(normal,textureLoad(previousNormal,vec2i(id.xy),0).xyz)>0.94 && length(nativeMotion.xy)<0.00001){previous=vec2i(id.xy);}
  else {previous=historyPixel(motion,normal,previousSurface,previousNormal,frame);}
  let historyIndex=select(0.0,f32(previous.y*i32(frame.size.x)+previous.x+1),previous.x>=0);
  textureStore(motionOutput,vec2i(id.xy),vec4f(motion.xyz,historyIndex));
}
