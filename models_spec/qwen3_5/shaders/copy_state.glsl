#version 450
layout(local_size_x=64) in;
layout(std430,binding=0) restrict buffer Ckpt { vec4 a[]; };
layout(std430,binding=1) restrict buffer State { vec4 b[]; };
layout(std430,binding=2) readonly restrict buffer Control { uint t[]; };
layout(push_constant) uniform Params { uint base,count,dir,extra; };
void main() {
    uint idx=gl_GlobalInvocationID.x;
    if(idx>=count) return;
    if(dir==0u) a[idx]=b[base+idx];
    else b[base+idx]=a[idx];
}
