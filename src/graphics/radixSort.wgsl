struct SortParams { count: u32, groups: u32, shift: u32, padding: u32 }
@group(0) @binding(0) var<storage,read> inputKeys: array<vec2u>;
@group(0) @binding(1) var<storage,read_write> outputKeys: array<vec2u>;
@group(0) @binding(2) var<storage,read_write> histograms: array<u32>;
@group(0) @binding(3) var<storage,read_write> prefixes: array<u32>;
@group(0) @binding(4) var<uniform> sortParams: SortParams;
var<workgroup> bins: array<atomic<u32>,16>;
var<workgroup> digits: array<u32,128>;
@compute @workgroup_size(128)
fn histogram(@builtin(global_invocation_id) id: vec3u,@builtin(local_invocation_index) lane: u32,@builtin(workgroup_id) group: vec3u) {
  if (lane<16u) { atomicStore(&bins[lane],0u); }
  workgroupBarrier();
  if(id.x<sortParams.count) { atomicAdd(&bins[(inputKeys[id.x].x>>sortParams.shift)&15u],1u); }
  workgroupBarrier();
  if(lane<16u) { histograms[group.x*16u+lane]=atomicLoad(&bins[lane]); }
}
@compute @workgroup_size(16)
fn prefix(@builtin(local_invocation_index) bin: u32) {
  var base=0u;
  for(var other=0u;other<bin;other++) {
    for(var group=0u;group<sortParams.groups;group++) { base+=histograms[group*16u+other]; }
  }
  for(var group=0u;group<sortParams.groups;group++) {
    prefixes[group*16u+bin]=base; base+=histograms[group*16u+bin];
  }
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id: vec3u,@builtin(local_invocation_index) lane: u32,@builtin(workgroup_id) group: vec3u) {
  var digit=16u;
  if(id.x<sortParams.count) { digit=(inputKeys[id.x].x>>sortParams.shift)&15u; }
  digits[lane]=digit; workgroupBarrier();
  if(id.x>=sortParams.count) { return; }
  var rank=0u;
  for(var i=0u;i<lane;i++) { rank+=u32(digits[i]==digit); }
  outputKeys[prefixes[group.x*16u+digit]+rank]=inputKeys[id.x];
}
