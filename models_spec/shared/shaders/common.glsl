#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#ifndef LOCAL_SIZE
#define LOCAL_SIZE 64
#endif
layout(local_size_x=LOCAL_SIZE) in;
layout(std430,binding=0) readonly restrict buffer Weights {uint w[];};
layout(std430,binding=1) restrict buffer State {float s[];};
layout(std430,binding=2) restrict buffer Control {uint t[];};
layout(push_constant) uniform Params {uint p[16];};
#define lid gl_LocalInvocationID.x
#define group (gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x)
#define id (group*64u+lid)
#define pos t[0]
const uint H=0,N=8192,T=16384,Q=32768,K=65536,V=73728,ATT=81920,F=98304,U=131072,Z=163840,B=172032,A=173056,ROUTE=174080,CHOICE=175104,EXPERT=180224,PART=262144,LOGITS=524288,MAXIMA=787000;
float wf(uint i){return uintBitsToFloat(w[i]);}
float bf(uint off,uint i){uint x=w[off+i/2];return uintBitsToFloat((i%2==0)?x<<16:x&0xffff0000u);}
vec4 bf4(uint off,uint i){uint a=w[off+i/2],b=w[off+i/2+1u];return uintBitsToFloat(uvec4(a<<16,a&0xffff0000u,b<<16,b&0xffff0000u));}
float hf(uint base,uint idx){vec2 v=unpackHalf2x16(w[base+(idx>>1)]);return (idx&1u)!=0u?v.y:v.x;}
float sig(float v){return 1./(1.+exp(-v));}
vec4 read4(uint i){return vec4(s[i],s[i+1],s[i+2],s[i+3]);}
void put4(uint i,vec4 a){s[i]=a.x;s[i+1]=a.y;s[i+2]=a.z;s[i+3]=a.w;}
#define gx gl_WorkGroupID.x
#define gy gl_WorkGroupID.y
#define POSB t[6]
uint rspan(uint r){
 if(r==0u||r==8192u) return 8192u;
 if(r==16384u) return 16384u;
 if(r==32768u) return 32768u;
 if(r==65536u||r==73728u) return 8192u;
 if(r==81920u) return 16384u;
 if(r==98304u||r==131072u) return 32768u;
 if(r==163840u) return 8192u;
 if(r==172032u||r==173056u||r==174080u) return 1024u;
 if(r==175104u) return 5120u;
 if(r==180224u) return 81920u;
 if(r==262144u) return 81920u;
 return 8192u;
}
uint roff(uint r,uint j){return t[8]+r*8u+j*rspan(r);}
