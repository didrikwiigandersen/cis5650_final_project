// ReSTIR DI adaptation: weighted RIS, capped temporal history, and biased
// spatial reservoir reuse. Global/local mixture PDFs include null cell draws.
// Bitterli et al., SIGGRAPH 2020, doi:10.1145/3386569.3392481.
@group(0) @binding(0) var<uniform> frame: LightingFrame;
@group(0) @binding(1) var<storage,read> lights: array<Light>;
@group(0) @binding(2) var<storage,read> staticKeys: array<vec2u>;
@group(0) @binding(3) var<storage,read> dynamicKeys: array<vec2u>;
@group(0) @binding(4) var<storage,read> cells: array<vec4u>;
@group(0) @binding(5) var<storage,read> inputReservoirs: array<Reservoir>;
@group(0) @binding(6) var<storage,read_write> outputReservoirs: array<Reservoir>;
@group(0) @binding(8) var normalImage: texture_2d<f32>;
@group(0) @binding(9) var surfaceImage: texture_2d<f32>;
@group(0) @binding(10) var motionImage: texture_2d<f32>;
fn blankReservoir() -> Reservoir { return Reservoir(0xffffffffu,0,0,0,vec2f(0),vec2f(0)); }
fn updateReservoir(r: ptr<function,Reservoir>, light: u32, uv: vec2f,weight: f32,pHat: f32,m: f32,rng: ptr<function,u32>) {
  (*r).m+=m;(*r).sum+=weight;
  if(weight>0.0 && randomFloat(rng)*(*r).sum<weight) {(*r).light=light;(*r).uv=uv;(*r).pHat=pHat;}
}
fn compatible(a: vec2i,b: vec2i) -> bool {
  if(any(b<vec2i(0))||any(b>=vec2i(frame.size.xy))){return false;}
  let n=textureLoad(normalImage,a,0).xyz;let other=textureLoad(normalImage,b,0).xyz;
  if(dot(n,other)<0.92){return false;}
  let d=textureLoad(surfaceImage,a,0).w;let e=textureLoad(surfaceImage,b,0).w;
  if(d==0.0||e==0.0){return false;}
  let world=textureLoad(surfaceImage,a,0).xyz;let otherWorld=textureLoad(surfaceImage,b,0).xyz;
  return abs(dot(world-otherWorld,n))<0.15 && distance(world,otherWorld)<8.0;
}
fn validHistory(pixel: vec2i) -> vec2i {
  return gatheredHistoryPixel(textureLoad(motionImage,pixel,0),frame);
}
fn proposalPdf(light: Light,cell: vec2i,total: u32) -> f32 {
  var local=0.0;let lightCell=cellFor(light.position.xyz,frame);let index=cellIndex(lightCell,frame);
  if(index!=0xffffffffu && all(abs(lightCell-cell)<=vec2i(1))) {
    let range=cells[index];let count=range.y-range.x+range.w-range.z;
    if(count>0u){local=1.0/(9.0*f32(count));}
  }
  return 0.5/f32(max(total,1u))+0.5*local;
}
fn selectedContribution(r: Reservoir,world: vec3f,normal: vec3f,roughness: f32) -> f32 {
  if(r.light==0xffffffffu||r.light>=arrayLength(&lights)){return 0.0;}
  return luminance(lightContribution(lights[r.light],r.uv,world,normal,vec3f(1),roughness,frame.camera.xyz));
}
@compute @workgroup_size(8,8)
fn initialTemporal(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)||id.z>=reservoirCount(frame)){return;}
  let pixel=vec2i(id.xy);let index=(id.y*frame.size.x+id.x)*reservoirCount(frame)+id.z;var r=blankReservoir();
  let depth=textureLoad(surfaceImage,pixel,0).w;
  if(depth==0.0){outputReservoirs[index]=r;return;}
  let world=textureLoad(surfaceImage,pixel,0).xyz;let surfaceNormal=textureLoad(normalImage,pixel,0);let n=surfaceNormal.xyz;
  let cell=cellFor(world,frame);
  let staticCount=frame.counts.x*4u+frame.counts.y;let total=staticCount+frame.counts.z*4u;
  var rng=hash32(index^hash32(frame.size.z));
  let candidates=max(1u,u32(frame.options.x)/reservoirCount(frame));
  for(var candidate=0u;candidate<candidates;candidate++) {
    var lightId=0xffffffffu;
    if(randomFloat(&rng)<0.5) {lightId=min(u32(randomFloat(&rng)*f32(total)),max(total,1u)-1u);}
    else {
      let neighbor=cell+vec2i(i32(randomFloat(&rng)*3.0)-1,i32(randomFloat(&rng)*3.0)-1);
      let neighborIndex=cellIndex(neighbor,frame);
      if(neighborIndex!=0xffffffffu){let range=cells[neighborIndex];let count=range.y-range.x+range.w-range.z;
        if(count>0u){let offset=min(u32(randomFloat(&rng)*f32(count)),count-1u);
          if(offset<range.y-range.x){lightId=staticKeys[range.x+offset].y;}else{lightId=dynamicKeys[range.z+offset-(range.y-range.x)].y;}
        }
      }
    }
    let uv=vec2f(randomFloat(&rng),randomFloat(&rng));
    var pHat=0.0;var weight=0.0;
    if(lightId!=0xffffffffu && total>0u){let light=lights[lightId];pHat=luminance(lightContribution(light,uv,world,n,vec3f(1),max(surfaceNormal.a,0.24),frame.camera.xyz));
      weight=pHat/max(proposalPdf(light,cell,total),1e-20);}
    updateReservoir(&r,lightId,uv,weight,pHat,1.0,&rng);
  }
  if(frame.counts.w>0u && frame.options.z>0.0){
    let previous=validHistory(pixel);
    if(previous.x>=0){var old=inputReservoirs[(u32(previous.y)*frame.size.x+u32(previous.x))*reservoirCount(frame)+id.z];
      // Object motion is separated from camera motion to shorten history on cars.
      let cameraClip=frame.previousViewProjection*vec4f(world,1);
      let cameraUV=vec2f(cameraClip.x*0.5,-cameraClip.y*0.5)/max(abs(cameraClip.w),1e-5)+0.5;
      let objectMotion=length(textureLoad(motionImage,pixel,0).xy-cameraUV);
      let historyLimit=f32(candidates)*select(20.0,3.0,objectMotion>0.002);
      let oldM=old.m;old.m=min(old.m,historyLimit);
      if(oldM>0.0){old.sum*=old.m/oldM;}
      let pHat=selectedContribution(old,world,n,max(surfaceNormal.a,0.24));
      let weight=pHat*old.sum/max(old.pHat,1e-20);
      updateReservoir(&r,old.light,old.uv,weight,pHat,old.m,&rng);
    }
  }
  outputReservoirs[index]=r;
}
@compute @workgroup_size(8,8)
fn spatialReuse(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)||id.z>=reservoirCount(frame)){return;}
  let index=(id.y*frame.size.x+id.x)*reservoirCount(frame)+id.z;let pixel=vec2i(id.xy);var r=inputReservoirs[index];
  let depth=textureLoad(surfaceImage,pixel,0).w;
  if(depth==0.0 || frame.counts.w!=1u){outputReservoirs[index]=r;return;}
  let world=textureLoad(surfaceImage,pixel,0).xyz;let surfaceNormal=textureLoad(normalImage,pixel,0);let n=surfaceNormal.xyz;
  var rng=hash32(index^hash32(frame.size.z+1729u));
  for(var sample=0u;sample<5u;sample++) {
    let angle=randomFloat(&rng)*6.2831853;let radius=2.0+randomFloat(&rng)*10.0;
    let neighbor=pixel+vec2i(vec2f(cos(angle),sin(angle))*radius);
    if(!compatible(pixel,neighbor)){continue;}
    var other=inputReservoirs[(u32(neighbor.y)*frame.size.x+u32(neighbor.x))*reservoirCount(frame)+id.z];
    let oldM=other.m;other.m=min(other.m,frame.options.x*10.0);
    if(oldM>0.0){other.sum*=other.m/oldM;}
    let pHat=selectedContribution(other,world,n,max(surfaceNormal.a,0.24));
    let weight=pHat*other.sum/max(other.pHat,1e-20);
    updateReservoir(&r,other.light,other.uv,weight,pHat,other.m,&rng);
  }
  outputReservoirs[index]=r;
}
