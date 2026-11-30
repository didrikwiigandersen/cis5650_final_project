@group(0) @binding(0) var<uniform> frame: LightingFrame;
@group(0) @binding(1) var<storage,read_write> lights: array<Light>;
@group(0) @binding(2) var<storage,read> primitives: array<Primitive>;
@group(0) @binding(3) var<storage,read> drawArguments: array<u32>;
@group(0) @binding(4) var<storage,read> fixtures: array<StreetFixture>;
@group(0) @binding(5) var<storage,read> vehicles: array<VehicleRenderState>;
@group(0) @binding(6) var<storage,read_write> keys: array<vec2u>;
@group(0) @binding(7) var<storage,read> staticKeys: array<vec2u>;
@group(0) @binding(8) var<storage,read> dynamicKeys: array<vec2u>;
@group(0) @binding(9) var<storage,read_write> cells: array<vec4u>;
@group(0) @binding(10) var<storage,read_write> lightCounts: array<atomic<u32>>;
@group(0) @binding(11) var<storage,read_write> blockSums: array<u32>;
@group(0) @binding(12) var<storage,read_write> blockPrefixes: array<u32>;
var<workgroup> lightScan: array<u32,128>;
fn emptyLight() -> Light {return Light(vec4f(0),vec4f(0),vec4f(0),vec4f(0),vec4f(0));}
@compute @workgroup_size(64)
fn staticLights(@builtin(global_invocation_id) id: vec3u) {
  let windowCapacity=frame.counts.x*4u;
  if(id.x>=windowCapacity+frame.counts.y){return;}
  var light=emptyLight();
  if(id.x<windowCapacity) {
    let part=id.x/4u;let face=id.x%4u;
    if(part<drawArguments[0]/36u) {
      let p=primitives[part];let normals=array<vec3f,4>(vec3f(1,0,0),vec3f(-1,0,0),vec3f(0,0,1),vec3f(0,0,-1));
      let n=normals[face];let u=vec3f(n.z,0,-n.x);
      let width=select(p.size.z,p.size.x,face>=2u);
      light=Light(vec4f(p.center.xyz+n*p.size.xyz*0.5+n*0.015,p.material.x),vec4f(n,3),
        vec4f(vec3f(select(0.0,1.0,p.material.z<1.5)),p.material.y),vec4f(u,width),vec4f(0,1,0,p.size.y));
    }
  } else {
    let road=fixtures[id.x-windowCapacity].road;
    let center=fixtureCenter(road)+rotateYaw(vec3f(0,7.32,-sign(road.w)*1.35),road.z);
    light=Light(vec4f(center,0),vec4f(0,-1,0,0),vec4f(175,105,42,0),vec4f(rotateYaw(vec3f(1,0,0),road.z),0.46),vec4f(rotateYaw(vec3f(0,0,1),road.z),0.88));
  }
  lights[id.x]=light;
  var cell=0xffffffffu;if(any(light.color.rgb>vec3f(0))){cell=cellIndex(cellFor(light.position.xyz,frame),frame);}
  keys[id.x]=vec2u(cell,id.x);
}
@compute @workgroup_size(64)
fn dynamicLights(@builtin(global_invocation_id) id: vec3u) {
  if(id.x>=arrayLength(&keys)){return;}
  let base=frame.counts.x*4u+frame.counts.y;
  var light=emptyLight();var cell=0xffffffffu;
  if(id.x<frame.counts.z*4u) {
    let v=vehicles[id.x/4u];let part=id.x%4u;let head=part<2u;
    let local=vec3f(select(-0.51,0.51,head)*v.dimensions.x,v.dimensions.y*-0.12,select(-0.29,0.29,part%2u==1u)*v.dimensions.z);
    let center=v.pose.xyz+rotateYaw(local,v.pose.w);
    let direction=normalize(rotateYaw(vec3f(select(-1.0,1.0,head),select(-0.1,-0.07,head),0),v.pose.w));
    light=Light(vec4f(center,0),vec4f(direction,select(2.0,1.0,head)),
      vec4f(select(vec3f(35,0.6,0.15),vec3f(1000,900,625),head),0),
      vec4f(rotateYaw(vec3f(0,0,1),v.pose.w),0.12),vec4f(0,1,0,0.08));
    cell=cellIndex(cellFor(center,frame),frame);
  }
  lights[base+id.x]=light;
  if(cell!=0xffffffffu){atomicAdd(&lightCounts[cell],1u);}
}
fn lowerBound(key: u32) -> u32 {
  var left=0u;var right=frame.counts.x*4u+frame.counts.y;
  loop {if(left>=right){break;}let middle=(left+right)/2u;
    if(staticKeys[middle].x<key){left=middle+1u;}else{right=middle;}}
  return left;
}
@compute @workgroup_size(64)
fn clearLightCounts(@builtin(global_invocation_id) id: vec3u) {
  if(id.x<u32(frame.grid.y*frame.grid.z)){atomicStore(&lightCounts[id.x],0u);}
}
@compute @workgroup_size(128)
fn scanLightCells(@builtin(global_invocation_id) id: vec3u,@builtin(local_invocation_index) lane: u32,@builtin(workgroup_id) group: vec3u) {
  let size=u32(frame.grid.y*frame.grid.z);var count=0u;
  if(id.x<size){count=atomicLoad(&lightCounts[id.x]);}
  lightScan[lane]=count;workgroupBarrier();
  for(var stride=1u;stride<128u;stride*=2u){
    var previous=0u;if(lane>=stride){previous=lightScan[lane-stride];}
    workgroupBarrier();lightScan[lane]+=previous;workgroupBarrier();
  }
  if(id.x<size){cells[id.x].z=lightScan[lane]-count;cells[id.x].w=count;}
  if(lane==127u){blockSums[group.x]=lightScan[lane];}
}
@compute @workgroup_size(128)
fn scanLightBlocks(@builtin(local_invocation_index) lane: u32) {
  let groups=(u32(frame.grid.y*frame.grid.z)+127u)/128u;var count=0u;
  if(lane<groups){count=blockSums[lane];}lightScan[lane]=count;workgroupBarrier();
  for(var stride=1u;stride<128u;stride*=2u){
    var previous=0u;if(lane>=stride){previous=lightScan[lane-stride];}
    workgroupBarrier();lightScan[lane]+=previous;workgroupBarrier();
  }
  if(lane<groups){blockPrefixes[lane]=lightScan[lane]-count;}
}
@compute @workgroup_size(64)
fn scatterLightCells(@builtin(global_invocation_id) id: vec3u) {
  if(id.x>=frame.counts.z*4u){return;}
  let lightId=frame.counts.x*4u+frame.counts.y+id.x;
  let cell=cellIndex(cellFor(lights[lightId].position.xyz,frame),frame);
  if(cell==0xffffffffu){return;}
  let rank=atomicAdd(&lightCounts[cell],1u);let offset=cells[cell].z+blockPrefixes[cell/128u];
  keys[offset+rank]=vec2u(cell,lightId);
}
@compute @workgroup_size(64)
fn cellRanges(@builtin(global_invocation_id) id: vec3u) {
  if(id.x>=u32(frame.grid.y*frame.grid.z)){return;}
  let start=cells[id.x].z+blockPrefixes[id.x/128u];let count=cells[id.x].w;
  cells[id.x]=vec4u(lowerBound(id.x),lowerBound(id.x+1u),start,start+count);
}
