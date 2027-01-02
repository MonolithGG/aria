#version 450
layout(local_size_x=256) in;
layout(std430,binding=0) restrict buffer Ckpt { float c[]; };
layout(std430,binding=1) restrict buffer State { float s[]; };
layout(std430,binding=2) readonly restrict buffer Control { uint t[]; };
layout(push_constant) uniform Params { uint base, count, dir, ckptOff; };
void main(){
 uint i=gl_GlobalInvocationID.x*4u;
 if(i>=count) return;
 if(i+3u<count){
  if(dir==0u){
   c[ckptOff+i]=s[base+i]; c[ckptOff+i+1u]=s[base+i+1u];
   c[ckptOff+i+2u]=s[base+i+2u]; c[ckptOff+i+3u]=s[base+i+3u];
  }else{
   s[base+i]=c[ckptOff+i]; s[base+i+1u]=c[ckptOff+i+1u];
   s[base+i+2u]=c[ckptOff+i+2u]; s[base+i+3u]=c[ckptOff+i+3u];
  }
 }else{
  for(uint k=0u;k<4u && i+k<count;k++){
   if(dir==0u) c[ckptOff+i+k]=s[base+i+k];
   else s[base+i+k]=c[ckptOff+i+k];
  }
 }
}
