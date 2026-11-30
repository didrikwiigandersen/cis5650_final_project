// Binary radix hierarchy from Karras, HPG 2012:
// https://research.nvidia.com/sites/default/files/pubs/2012-06_Maximizing-Parallelism-in/karras2012hpg_paper.pdf
// Bounds use independent leaf-range reductions and a compacted work queue.
// Range end is retained in hi.w; links.w becomes the stackless escape link.
struct Primitive { center: vec4f, size: vec4f, material: vec4f }
struct BvhNode { lo: vec4f, hi: vec4f, links: vec4u }
struct BvhParams { capacity: u32, dynamic: u32, vehicles: u32, padding: u32, extent: vec4f }
@group(0) @binding(0) var<storage,read_write> primitives: array<Primitive>;
@group(0) @binding(1) var<storage,read_write> keys: array<vec2u>;
@group(0) @binding(2) var<storage,read_write> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> drawArguments: array<u32>;
@group(0) @binding(4) var<uniform> bvhParams: BvhParams;
@group(0) @binding(6) var<storage,read_write> parents: array<u32>;
struct BoundsWork { count: atomic<u32>, dispatch: array<u32,3>, nodes: array<u32> }
@group(0) @binding(7) var<storage,read_write> boundsWork: BoundsWork;
struct BoundsWorkRead { count: u32, dispatch: array<u32,3>, nodes: array<u32> }
@group(0) @binding(8) var<storage,read> boundsInput: BoundsWorkRead;
@group(0) @binding(5) var<storage,read> poses: array<VehicleRenderState>;
fn primitiveCount() -> u32 { return min(bvhParams.capacity,select(drawArguments[0]/36u,bvhParams.vehicles*9u,bvhParams.dynamic==1u)); }
fn expandBits(value: u32) -> u32 {
  var x=value&1023u;x=(x|(x<<16u))&0x030000ffu;x=(x|(x<<8u))&0x0300f00fu;
  x=(x|(x<<4u))&0x030c30c3u;x=(x|(x<<2u))&0x09249249u;return x;
}
fn worldBounds(p: Primitive) -> mat2x3f {
  let c=abs(cos(p.center.w));let s=abs(sin(p.center.w));let h=p.size.xyz*0.5;
  let extent=vec3f(c*h.x+s*h.z,h.y,s*h.x+c*h.z);
  return mat2x3f(p.center.xyz-extent,p.center.xyz+extent);
}
@compute @workgroup_size(64)
fn generateVehicles(@builtin(global_invocation_id) id: vec3u) {
  if(id.x>=bvhParams.vehicles*9u) { return; }
  let vehicle=poses[id.x/9u];let part=vehiclePart(id.x%9u,vehicle.dimensions.w==1.0);
  primitives[id.x]=Primitive(vec4f(vehicle.pose.xyz+rotateYaw(part.center*vehicle.dimensions.xyz,vehicle.pose.w),vehicle.pose.w),
    vec4f(part.size*vehicle.dimensions.xyz,0),vec4f(0));
}
@compute @workgroup_size(64)
fn generateKeys(@builtin(global_invocation_id) id: vec3u) {
  if(id.x>=bvhParams.capacity) { return; }
  var key=0xffffffffu;
  if(id.x<primitiveCount()) {
    let p=vec3u(clamp(primitives[id.x].center.xyz/bvhParams.extent.xyz,vec3f(0),vec3f(0.99999))*1024.0);
    key=(expandBits(p.x)<<2u)|(expandBits(p.y)<<1u)|expandBits(p.z);
  }
  keys[id.x]=vec2u(key,id.x);
}
fn delta(a: i32,b: i32,n: i32) -> i32 {
  if(b<0 || b>=n) {return -1;}
  let x=keys[u32(a)].x^keys[u32(b)].x;
  if(x==0u) {return 32+i32(countLeadingZeros(u32(a)^u32(b)));}
  return i32(countLeadingZeros(x));
}
@compute @workgroup_size(64)
fn topology(@builtin(global_invocation_id) id: vec3u) {
  let n=i32(primitiveCount());let i=i32(id.x);
  if(n==0 && i==0) {nodes[0]=BvhNode(vec4f(0),vec4f(0),vec4u(0xffffffffu));}
  if(i>=n-1) {return;}
  let direction=select(-1,1,delta(i,i+1,n)>=delta(i,i-1,n));
  let minimum=delta(i,i-direction,n);var maximumLength=2;
  loop {if(delta(i,i+maximumLength*direction,n)<=minimum){break;} maximumLength*=2;}
  var length=0;var step=maximumLength/2;
  loop {if(step<1){break;}if(delta(i,i+(length+step)*direction,n)>minimum){length+=step;}step/=2;}
  let j=i+length*direction;let sharedPrefix=delta(i,j,n);
  var splitLength=0;step=length;
  loop {step=(step+1)/2;if(delta(i,i+(splitLength+step)*direction,n)>sharedPrefix){splitLength+=step;}if(step<=1){break;}}
  let split=i+splitLength*direction+min(direction,0);
  let first=min(i,j);let last=max(i,j);
  let left=select(u32(split),u32(n-1+split),first==split);
  let right=select(u32(split+1),u32(n-1+split+1),last==split+1);
  nodes[id.x]=BvhNode(vec4f(0),vec4f(0,0,0,f32(last)),vec4u(left,right,u32(first),u32(last)));
}
@compute @workgroup_size(64)
fn leafBounds(@builtin(global_invocation_id) id: vec3u) {
  let n=primitiveCount();if(id.x>=n){return;}
  let primitive=keys[id.x].y;let bounds=worldBounds(primitives[primitive]);
  // Cache the local-frame rotation in leaf metadata for all subsequent rays.
  let yaw=primitives[primitive].center.w;
  nodes[n-1u+id.x]=BvhNode(vec4f(bounds[0],cos(yaw)),vec4f(bounds[1],sin(yaw)),vec4u(0xffffffffu,0xffffffffu,primitive,nodes[n-1u+id.x].links.w));
}
// Small leaf ranges use one invocation. Larger reductions are compacted into
// a GPU work queue so an indirect dispatch launches only cooperative tasks.
@compute @workgroup_size(64)
fn classifyBounds(@builtin(global_invocation_id) id: vec3u) {
  let n=primitiveCount();if(id.x+1u>=n){return;}
  let first=nodes[id.x].links.z;let last=u32(nodes[id.x].hi.w);
  if(last-first>=16u){let task=atomicAdd(&boundsWork.count,1u);boundsWork.nodes[task]=id.x;return;}
  var lo=vec3f(1e30);var hi=vec3f(-1e30);
  for(var leaf=first;leaf<=last;leaf++){
    let bounds=worldBounds(primitives[keys[leaf].y]);lo=min(lo,bounds[0]);hi=max(hi,bounds[1]);
  }
  nodes[id.x].lo=vec4f(lo,1);nodes[id.x].hi=vec4f(hi,f32(last));
}
@compute @workgroup_size(1)
fn prepareBounds() {
  let count=atomicLoad(&boundsWork.count);
  boundsWork.dispatch[0]=min(count,65535u);boundsWork.dispatch[1]=(count+65534u)/65535u;boundsWork.dispatch[2]=1u;
}
var<workgroup> lowerBounds: array<vec3f,64>;
var<workgroup> upperBounds: array<vec3f,64>;
// Independent leaf-range reductions avoid cross-workgroup synchronization.
@compute @workgroup_size(64)
fn internalBounds(@builtin(workgroup_id) group: vec3u,@builtin(local_invocation_index) lane: u32) {
  let task=group.x+group.y*65535u;let valid=task<boundsInput.count;
  var nodeIndex=0u;var range=vec2u(0);
  if(valid){nodeIndex=boundsInput.nodes[task];range=vec2u(nodes[nodeIndex].links.z,u32(nodes[nodeIndex].hi.w));}
  var lo=vec3f(1e30);var hi=vec3f(-1e30);
  for(var leaf=range.x+lane;leaf<=range.y;leaf+=64u) {
    let bounds=worldBounds(primitives[keys[leaf].y]);lo=min(lo,bounds[0]);hi=max(hi,bounds[1]);
  }
  lowerBounds[lane]=lo;upperBounds[lane]=hi;workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u) {
    if(lane<stride) {lowerBounds[lane]=min(lowerBounds[lane],lowerBounds[lane+stride]);upperBounds[lane]=max(upperBounds[lane],upperBounds[lane+stride]);}
    workgroupBarrier();
  }
  if(lane==0u && valid) {nodes[nodeIndex].lo=vec4f(lowerBounds[0],1);nodes[nodeIndex].hi=vec4f(upperBounds[0],f32(range.y));}
}

@compute @workgroup_size(64)
fn parentLinks(@builtin(global_invocation_id) id: vec3u) {
  let n=primitiveCount();if(id.x==0u){parents[0]=0xffffffffu;}
  if(id.x+1u>=n){return;}
  let children=nodes[id.x].links.xy;parents[children.x]=id.x;parents[children.y]=id.x;
}
@compute @workgroup_size(64)
fn escapeLinks(@builtin(global_invocation_id) id: vec3u) {
  let n=primitiveCount();if(n==0u||id.x>=n*2u-1u){return;}
  var current=id.x;var escape=0xffffffffu;
  loop {
    let parent=parents[current];if(parent==0xffffffffu){break;}
    if(nodes[parent].links.x==current){escape=nodes[parent].links.y;break;}
    current=parent;
  }
  nodes[id.x].links.w=escape;
}
