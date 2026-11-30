@group(0) @binding(0) var<uniform> frame: LightingFrame;
@group(0) @binding(1) var<storage,read> lights: array<Light>;
@group(0) @binding(2) var<storage,read> reservoirs: array<Reservoir>;
@group(0) @binding(3) var<storage,read> staticPrimitives: array<Primitive>;
@group(0) @binding(4) var<storage,read> staticNodes: array<BvhNode>;
@group(0) @binding(5) var<storage,read> movingPrimitives: array<Primitive>;
@group(0) @binding(6) var<storage,read> movingNodes: array<BvhNode>;
@group(0) @binding(7) var surfaceImage: texture_2d<f32>;
@group(0) @binding(8) var normalImage: texture_2d<f32>;
@group(0) @binding(12) var lightingOutput: texture_storage_2d<rgba16float,write>;
@group(0) @binding(13) var specularOutput: texture_storage_2d<rgba16float,write>;
fn inverseDirection(direction: vec3f) -> vec3f {
  return select(sign(direction+vec3f(1e-30))*vec3f(1e20),1.0/select(vec3f(1),direction,abs(direction)>vec3f(1e-8)),abs(direction)>vec3f(1e-8));
}
fn boxHit(origin: vec3f,inverse: vec3f,lo: vec3f,hi: vec3f,maximum: f32) -> bool {
  let a=(lo-origin)*inverse;let b=(hi-origin)*inverse;
  let near=max(max(min(a.x,b.x),min(a.y,b.y)),min(a.z,b.z));
  let far=min(min(max(a.x,b.x),max(a.y,b.y)),max(a.z,b.z));
  return far>=max(near,0.002) && near<maximum;
}
fn occluded(origin: vec3f,direction: vec3f,maximum: f32,moving: bool) -> bool {
  var index=0u;let inverse=inverseDirection(direction);var iterations=0u;
  let limit=select(arrayLength(&staticNodes),arrayLength(&movingNodes),moving);
  loop {
    if(index==0xffffffffu){return false;}
    var node: BvhNode;if(moving){node=movingNodes[index];}else{node=staticNodes[index];}
    if(node.links.z==0xffffffffu){return false;}
    let intersects=boxHit(origin,inverse,node.lo.xyz,node.hi.xyz,maximum);
    if(intersects && node.links.x==0xffffffffu){
      // For orthogonal cuboids the leaf's AABB is already the exact shape.
      if(abs(node.hi.w)<1e-7 || abs(node.lo.w)<1e-7){return true;}
      var p: Primitive;if(moving){p=movingPrimitives[node.links.z];}else{p=staticPrimitives[node.links.z];}
      let c=node.lo.w;let s=node.hi.w;let delta=origin-p.center.xyz;
      let local=vec3f(delta.x*c+delta.z*s,delta.y,-delta.x*s+delta.z*c);
      let ray=vec3f(direction.x*c+direction.z*s,direction.y,-direction.x*s+direction.z*c);
      if(boxHit(local,inverseDirection(ray),-p.size.xyz*0.5,p.size.xyz*0.5,maximum)){return true;}
    }
    index=select(node.links.w,node.links.x,intersects && node.links.x!=0xffffffffu);
    iterations++;
    if(iterations>limit){return true;}
  }
}
fn visible(origin: vec3f,direction: vec3f,distance: f32) -> bool {
  if(occluded(origin,direction,distance,false)){return false;}
  return !occluded(origin,direction,distance,true);
}
@compute @workgroup_size(8,8)
fn shade(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)){return;}
  let pixel=vec2i(id.xy);let surface=textureLoad(surfaceImage,pixel,0);
  if(surface.w==0.0){
    textureStore(lightingOutput,pixel,vec4f(0));textureStore(specularOutput,pixel,vec4f(0));return;
  }
  let world=surface.xyz;let normal=textureLoad(normalImage,pixel,0);let n=normal.xyz;
  let roughness=max(normal.a,0.24);
  var irradiance=mix(frame.ambient.rgb*0.45,frame.ambient.rgb,max(0.0,n.y)*0.5+0.5);
  var specular=vec3f(0);
  let origin=world+n*0.035;
  let cosine=max(0.0,dot(n,frame.sun.xyz));
  if(cosine>0.0 && frame.sunColor.w>0.001 && visible(origin,frame.sun.xyz,3000.0)){
    irradiance+=frame.sunColor.rgb*frame.sunColor.w*cosine;
    let halfway=normalize(frame.sun.xyz+normalize(frame.camera.xyz-world));
    let highlight=pow(max(dot(n,halfway),0.0),mix(100.0,6.0,roughness))*(1.0-roughness)*0.18;
    specular+=frame.sunColor.rgb*frame.sunColor.w*highlight;
  }
  var localDiffuse=vec3f(0);var localSpecular=vec3f(0);
  for(var sample=0u;sample<reservoirCount(frame);sample++){
    let r=reservoirs[(id.y*frame.size.x+id.x)*reservoirCount(frame)+sample];
    if(r.light==0xffffffffu||r.m<=0.0||r.pHat<=1e-20){continue;}
    let light=lights[r.light];let point=lightPoint(light,r.uv);let offset=point-origin;let rayLength=length(offset);
    if(rayLength<=0.01 || !visible(origin,offset/rayLength,max(0.001,rayLength-0.04))){continue;}
    let weight=r.sum/(r.m*r.pHat);
    localDiffuse+=lightContribution(light,r.uv,world,n,vec3f(1),1.0,frame.camera.xyz)*weight;
    localSpecular+=lightContribution(light,r.uv,world,n,vec3f(0),roughness,frame.camera.xyz)*weight;
  }
  irradiance+=localDiffuse*(frame.ambient.w/f32(reservoirCount(frame)));
  specular+=localSpecular*(frame.ambient.w/f32(reservoirCount(frame)));
  textureStore(lightingOutput,pixel,vec4f(clamp(irradiance,vec3f(0),vec3f(30000)),1));
  textureStore(specularOutput,pixel,vec4f(clamp(specular,vec3f(0),vec3f(30000)),1));
}
