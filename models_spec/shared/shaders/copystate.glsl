#version 450
layout(local_size_x=64) in;
layout(std430,binding=0) restrict buffer Ckpt { float c[]; };
layout(std430,binding=1) restrict buffer State { float s[]; };
layout(std430,binding=2) readonly restrict buffer Control { uint t[]; };
layout(push_constant) uniform Params { uint base, count, dir, ckptOff; };
void main(){
 uint i=gl_GlobalInvocationID.x;
 if(i>=count) return;
 if(dir==0u) c[ckptOff+i]=s[base+i];
 else s[base+i]=c[ckptOff+i];
}
