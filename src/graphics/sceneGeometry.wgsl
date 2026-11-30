@group(0) @binding(0) var<storage,read> buildingParts: array<Primitive>;
@group(0) @binding(1) var<storage,read> buildingDraw: array<u32>;
@group(0) @binding(2) var<storage,read> fixtures: array<StreetFixture>;
@group(0) @binding(3) var<storage,read> walks: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> sceneParts: array<Primitive>;
@group(0) @binding(5) var<storage,read_write> sceneDraw: array<u32>;
@group(0) @binding(6) var<uniform> sceneCounts: vec4u;
@compute @workgroup_size(64)
fn assembleScene(@builtin(global_invocation_id) id: vec3u) {
  let buildingCount=buildingDraw[0]/36u;
  let total=buildingCount+sceneCounts.x*4u+sceneCounts.y*4u;
  if(id.x==0u){sceneDraw[0]=total*36u;sceneDraw[1]=1u;sceneDraw[2]=0u;sceneDraw[3]=0u;}
  if(id.x>=total){return;}
  if(id.x<buildingCount){sceneParts[id.x]=buildingParts[id.x];return;}
  let index=id.x-buildingCount;
  var center=vec3f(0);var size=vec3f(0);var yaw=0.0;
  if(index<sceneCounts.x*4u){
    let road=fixtures[index/4u].road;let part=fixturePart(index%4u,road);
    center=fixtureCenter(road)+rotateYaw(part.center,road.z);size=part.size;yaw=road.z;
  }else{
    let walk=(index-sceneCounts.x*4u)/4u;let part=(index-sceneCounts.x*4u)%4u;
    let a=walks[walk*2u];let b=walks[walk*2u+1u];
    let side=select(-1.0,1.0,part>=2u);let curb=part%2u==0u;
    size=vec3f(b.x,select(0.15,0.22,curb),select(1.5,0.18,curb));
    center=vec3f(a.x,0,a.y)+rotateYaw(vec3f(0,size.y*0.5,side*(a.w+select(0.95,0.18,curb))),a.z);yaw=a.z;
  }
  sceneParts[id.x]=Primitive(vec4f(center,yaw),vec4f(size,0),vec4f(0,0,2,0));
}
