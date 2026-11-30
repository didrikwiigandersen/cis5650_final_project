@group(0) @binding(0) var<uniform> frame: LightingFrame;
@group(0) @binding(1) var inputImage: texture_2d<f32>;
@group(0) @binding(2) var historyImage: texture_2d<f32>;
@group(0) @binding(3) var normalImage: texture_2d<f32>;
@group(0) @binding(4) var surfaceImage: texture_2d<f32>;
@group(0) @binding(5) var motionImage: texture_2d<f32>;
@group(0) @binding(6) var previousSurface: texture_2d<f32>;
@group(0) @binding(7) var previousNormal: texture_2d<f32>;
@group(0) @binding(8) var outputImage: texture_storage_2d<rgba16float,write>;
@group(0) @binding(9) var<uniform> filterParameters: vec4u;
@group(0) @binding(10) var emissionImage: texture_2d<f32>;
@group(0) @binding(11) var bloomImage: texture_2d<f32>;
@group(0) @binding(12) var linearSampler: sampler;
@group(0) @binding(13) var nativeAlbedo: texture_2d<f32>;
@group(0) @binding(14) var nativeNormal: texture_2d<f32>;
@group(0) @binding(15) var nativeDepth: texture_depth_2d;
@group(0) @binding(16) var specularImage: texture_2d<f32>;
@group(0) @binding(17) var specularHistory: texture_2d<f32>;
@group(0) @binding(18) var specularOutput: texture_storage_2d<rgba16float,write>;
@group(0) @binding(19) var skyImage: texture_2d<f32>;
fn clampedPixel(pixel: vec2i) -> vec2i {return clamp(pixel,vec2i(0),vec2i(frame.size.xy)-1);}

// Accumulate lighting separately from material colors and emission.
@compute @workgroup_size(8,8)
fn temporal(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)){return;}
  let pixel=vec2i(id.xy);let current=textureLoad(inputImage,pixel,0).rgb;
  let currentSpecular=textureLoad(specularImage,pixel,0).rgb;
  if(frame.options.y==0.0){textureStore(outputImage,pixel,vec4f(current,1));textureStore(specularOutput,pixel,vec4f(currentSpecular,1));return;}
  var color=current;var specular=currentSpecular;var age=1.0;
  let motion=textureLoad(motionImage,pixel,0);let oldPixel=gatheredHistoryPixel(motion,frame);
  let surface=textureLoad(surfaceImage,pixel,0);
  if(frame.size.w>0u && motion.w>0.0 && surface.w>0.0 && all(oldPixel>=vec2i(0))&&all(oldPixel<vec2i(frame.size.xy))){
    let oldSurface=textureLoad(previousSurface,oldPixel,0);
    let normal=textureLoad(normalImage,pixel,0);let oldNormal=textureLoad(previousNormal,oldPixel,0);
    if(abs(oldSurface.w-motion.z)<max(0.000002,abs(motion.z)*0.005)&&dot(normal.xyz,oldNormal.xyz)>0.94){
      var mean=vec3f(0);var square=vec3f(0);var specMean=vec3f(0);var specSquare=vec3f(0);
      var neighbors=0.0;
      for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
        let p=clampedPixel(pixel+vec2i(x,y));
        if(dot(normal.xyz,textureLoad(normalImage,p,0).xyz)<0.9){continue;}
        let sample=textureLoad(inputImage,p,0).rgb;let highlight=textureLoad(specularImage,p,0).rgb;
        mean+=sample;square+=sample*sample;specMean+=highlight;specSquare+=highlight*highlight;neighbors+=1.0;
      }}
      mean/=max(neighbors,1.0);square/=max(neighbors,1.0);specMean/=max(neighbors,1.0);specSquare/=max(neighbors,1.0);
      let deviation=sqrt(max(square-mean*mean,vec3f(0.0001)));
      let specDeviation=sqrt(max(specSquare-specMean*specMean,vec3f(0.0001)));
      let old=textureLoad(historyImage,oldPixel,0);
      let cameraClip=frame.previousViewProjection*vec4f(surface.xyz,1);
      let cameraUV=vec2f(cameraClip.x*0.5,-cameraClip.y*0.5)/max(abs(cameraClip.w),1e-5)+0.5;
      let limit=select(40.0,6.0,length(motion.xy-cameraUV)>0.002);
      age=min(limit,old.a+1.0);
      // Apply variance clamping gradually; depth and normal checks reject disocclusions.
      let history=mix(old.rgb,clamp(old.rgb,max(vec3f(0),mean-2.5*deviation),mean+2.5*deviation),1.0/age);
      color=mix(history,current,1.0/age);
      if(abs(normal.a-oldNormal.a)<0.15){
        let oldSpec=textureLoad(specularHistory,oldPixel,0).rgb;
        let stableSpec=mix(oldSpec,clamp(oldSpec,max(vec3f(0),specMean-2.0*specDeviation),specMean+2.0*specDeviation),1.0/age);
        specular=mix(stableSpec,currentSpecular,max(0.04,1.0/age));
      }
    }
  }
  textureStore(outputImage,pixel,vec4f(color,age));textureStore(specularOutput,pixel,vec4f(specular,age));
}

@compute @workgroup_size(8,8)
fn atrous(@builtin(global_invocation_id) id: vec3u) {
  if(any(id.xy>=frame.size.xy)){return;}
  let pixel=vec2i(id.xy);let center=textureLoad(inputImage,pixel,0).rgb;
  let centerSpec=textureLoad(specularImage,pixel,0).rgb;let surface=textureLoad(surfaceImage,pixel,0);
  if(surface.w==0.0||frame.options.y==0.0){textureStore(outputImage,pixel,vec4f(center,1));textureStore(specularOutput,pixel,vec4f(centerSpec,1));return;}
  let normal=textureLoad(normalImage,pixel,0);let n=normal.xyz;
  var diffuseLimit=1e20;var specularLimit=1e20;
  if(filterParameters.y==1u){
    // Clamp isolated bright samples against the same-surface neighborhood median.
    var diffuseValues: array<f32,9>;var specularValues: array<f32,9>;
    for(var i=0u;i<9u;i++){
      let p=clampedPixel(pixel+vec2i(i32(i%3u)-1,i32(i/3u)-1));
      let other=textureLoad(surfaceImage,p,0);let nn=textureLoad(normalImage,p,0);
      let compatible=other.w>0.0 && dot(n,nn.xyz)>0.94 && abs(dot(other.xyz-surface.xyz,n))<0.15;
      diffuseValues[i]=luminance(select(center,textureLoad(inputImage,p,0).rgb,compatible));
      specularValues[i]=luminance(select(centerSpec,textureLoad(specularImage,p,0).rgb,compatible));
    }
    for(var i=1u;i<9u;i++){
      var j=i;
      loop {if(j==0u){break;}let a=min(diffuseValues[j-1u],diffuseValues[j]);let b=max(diffuseValues[j-1u],diffuseValues[j]);diffuseValues[j-1u]=a;diffuseValues[j]=b;
        let sa=min(specularValues[j-1u],specularValues[j]);let sb=max(specularValues[j-1u],specularValues[j]);specularValues[j-1u]=sa;specularValues[j]=sb;j--;}
    }
    diffuseLimit=max(0.25,diffuseValues[4]*6.0);
    specularLimit=max(0.05,specularValues[4]*8.0);
  }
  var sum=vec3f(0);var specSum=vec3f(0);var total=0.0;var specTotal=0.0;let stride=i32(filterParameters.x);
  for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
    let neighbor=clampedPixel(pixel+vec2i(x,y)*stride);let other=textureLoad(surfaceImage,neighbor,0);
    if(other.w==0.0){continue;}
    let nn=textureLoad(normalImage,neighbor,0);
    let cosine=max(0.0,dot(n,nn.xyz));let cosine2=cosine*cosine;let cosine4=cosine2*cosine2;
    let plane=abs(dot(other.xyz-surface.xyz,n));
    let kernel=select(1.0,2.0,x==0)*select(1.0,2.0,y==0);
    let weight=kernel*cosine4*cosine4/(1.0+plane*plane*100.0);
    let sample=textureLoad(inputImage,neighbor,0).rgb;
    sum+=sample*min(1.0,diffuseLimit/max(luminance(sample),1e-5))*weight;total+=weight;
    let roughnessWeight=1.0/(1.0+abs(nn.a-normal.a)*40.0);
    let specWeight=weight*roughnessWeight;
    let highlight=textureLoad(specularImage,neighbor,0).rgb;
    specSum+=highlight*min(1.0,specularLimit/max(luminance(highlight),1e-5))*specWeight;specTotal+=specWeight;
  }}
  textureStore(outputImage,pixel,vec4f(sum/max(total,1e-5),1));
  textureStore(specularOutput,pixel,vec4f(specSum/max(specTotal,1e-5),1));
}

struct CompositeVertex {@builtin(position) position: vec4f,@location(0) uv: vec2f}
@vertex fn compositeVS(@builtin(vertex_index) index: u32) -> CompositeVertex {
  let points=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));let p=points[index];
  return CompositeVertex(vec4f(p,0,1),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}

// Reconstruct low-resolution lighting before applying native-resolution materials.
@fragment fn compositeFS(input: CompositeVertex) -> @location(0) vec4f {
  let nativeSize=textureDimensions(nativeDepth);let pixel=clamp(vec2i(input.uv*vec2f(nativeSize)),vec2i(0),vec2i(nativeSize)-1);
  let depth=textureLoad(nativeDepth,pixel,0);
  if(depth==0.0){return vec4f(textureSampleLevel(skyImage,linearSampler,input.uv,0).rgb,1);}
  let uv=(vec2f(pixel)+0.5)/vec2f(nativeSize);let world=worldFromUV(uv,depth,frame);
  let normal=textureLoad(nativeNormal,pixel,0).xyz;let material=textureLoad(nativeAlbedo,pixel,0);
  let coordinate=uv*vec2f(frame.size.xy)-0.5;let base=vec2i(floor(coordinate));let fraction=fract(coordinate);
  var diffuse=vec3f(0);var specular=vec3f(0);var total=0.0;var specTotal=0.0;
  for(var y=0;y<2;y++){for(var x=0;x<2;x++){
    let p=clampedPixel(base+vec2i(x,y));let surface=textureLoad(surfaceImage,p,0);
    if(surface.w==0.0){continue;}
    let guide=textureLoad(normalImage,p,0);let cosine=max(0.0,dot(normal,guide.xyz));
    let plane=abs(dot(world-surface.xyz,normal));
    let normal2=cosine*cosine;let normal4=normal2*normal2;
    let bilinear=select(1.0-fraction.x,fraction.x,x==1)*select(1.0-fraction.y,fraction.y,y==1);
    let weight=max(0.001,bilinear)*normal4*normal4/(1.0+plane*plane*400.0);
    diffuse+=textureLoad(inputImage,p,0).rgb*weight;total+=weight;
    let specWeight=weight/(1.0+abs(material.a-guide.a)*40.0);
    specular+=textureLoad(specularImage,p,0).rgb*specWeight;specTotal+=specWeight;
  }}
  let ambient=mix(frame.ambient.rgb*0.45,frame.ambient.rgb,max(0.0,normal.y)*0.5+0.5);
  diffuse=mix(ambient,diffuse/max(total,1e-5),smoothstep(0.001,0.02,total));
  specular=specular/max(specTotal,1e-5)*smoothstep(0.001,0.02,specTotal);
  var color=material.rgb*diffuse+specular+textureLoad(emissionImage,pixel,0).rgb*frame.ambient.w;
  let haze=min(0.65,1.0-exp(-distance(world,frame.camera.xyz)*frame.camera.w));
  color=mix(color,frame.ambient.rgb*2.0,haze);
  return vec4f(max(color,vec3f(0)),1);
}

@compute @workgroup_size(8,8)
fn bloomExtract(@builtin(global_invocation_id) id: vec3u) {
  let size=textureDimensions(outputImage);if(any(id.xy>=size)){return;}
  let nativeSize=vec2i(textureDimensions(inputImage));let base=vec2i(id.xy)*4;var sum=vec3f(0);
  for(var y=0;y<4;y++){for(var x=0;x<4;x++){
    let pixel=clamp(base+vec2i(x,y),vec2i(0),nativeSize-1);let color=textureLoad(inputImage,pixel,0).rgb;
    let brightness=luminance(color)*frame.grid.w;
    sum+=color*max(0.0,brightness-1.3)/max(brightness,1e-5);
  }}
  textureStore(outputImage,vec2i(id.xy),vec4f(sum/16.0,1));
}
@compute @workgroup_size(8,8)
fn bloomBlur(@builtin(global_invocation_id) id: vec3u) {
  let size=textureDimensions(outputImage);if(any(id.xy>=size)){return;}
  var sum=vec3f(0);var total=0.0;
  for(var i=-5;i<=5;i++){
    let pixel=clamp(vec2i(id.xy)+vec2i(filterParameters.yz)*i,vec2i(0),vec2i(size)-1);
    let weight=exp(-f32(i*i)/10.0);sum+=textureLoad(inputImage,pixel,0).rgb*weight;total+=weight;
  }
  textureStore(outputImage,vec2i(id.xy),vec4f(sum/total,1));
}
fn displayColor(uv: vec2f) -> vec3f {
  var color=textureSampleLevel(inputImage,linearSampler,uv,0).rgb;
  color+=textureSampleLevel(bloomImage,linearSampler,uv,0).rgb*frame.options.w;
  color*=frame.grid.w;
  color=clamp((color*(2.51*color+0.03))/(color*(2.43*color+0.59)+0.14),vec3f(0),vec3f(1));
  return pow(color,vec3f(1.0/2.2));
}
@fragment fn presentFS(input: CompositeVertex) -> @location(0) vec4f {
  let texel=1.0/vec2f(textureDimensions(inputImage));let centre=displayColor(input.uv);
  let north=displayColor(input.uv-vec2f(0,texel.y));let south=displayColor(input.uv+vec2f(0,texel.y));
  let west=displayColor(input.uv-vec2f(texel.x,0));let east=displayColor(input.uv+vec2f(texel.x,0));
  let luma=luminance(centre);let ln=luminance(north);let ls=luminance(south);let lw=luminance(west);let le=luminance(east);
  let minimum=min(luma,min(min(ln,ls),min(lw,le)));let maximum=max(luma,max(max(ln,ls),max(lw,le)));
  let contrast=maximum-minimum;
  if(contrast<max(0.045,maximum*0.16)){return vec4f(centre,1);}
  let gradient=vec2f(-(ls-ln),le-lw);let direction=gradient/max(length(gradient),0.0001);
  let a=displayColor(input.uv+direction*texel*0.4);let b=displayColor(input.uv-direction*texel*0.4);
  return vec4f(mix(centre,(a+b)*0.5,0.42),1);
}
