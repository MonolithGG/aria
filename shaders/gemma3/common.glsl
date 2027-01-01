// Aria storage ABI. Offsets in 32-bit words, activations and KV in FP32.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=64) in;
layout(std430,binding=0) readonly restrict buffer Weights { uint w[]; };
layout(std430,binding=1) restrict buffer State { float s[]; };
layout(std430,binding=2) restrict buffer Control { uint t[]; };
layout(push_constant) uniform Params { uint layer,cache,param,extra; };
// Separate scratch slices make a causal eight-token prefill possible.
const uint STEP=43264,LOGITS=8*STEP,MAXIMA=LOGITS+262144;
#define H (gl_WorkGroupID.y*STEP)
#define N (H+640u)
#define Q (H+1280u)
#define ATT (H+2816u)
#define TMP (H+3840u)
#define F (H+4480u)
#define PART (H+6656u)
const uint PREFIX=16,HEAD=256,STRIDE=260;
#define lid gl_LocalInvocationID.x
#define group gl_WorkGroupID.x
#define base (32u+layer*16u)
#define pos (t[0]+gl_WorkGroupID.y)
#define globalLayer ((layer%6u)==5u)
float wf(uint i) { return uintBitsToFloat(w[i]); }
vec4 weight4(uint i) { return vec4(wf(i),wf(i+1),wf(i+2),wf(i+3)); }
vec4 read4(uint i) { return vec4(s[i],s[i+1],s[i+2],s[i+3]); }
void put4(uint i,vec4 v) { s[i]=v.x; s[i+1]=v.y; s[i+2]=v.z; s[i+3]=v.w; }
float rs(float sum,uint width) {return inversesqrt(subgroupAdd(sum)/float(width)+1e-6);}
uint slot(uint position){ return globalLayer ? position : (position%520u); }
uint kv(uint position){ return cache+slot(position)*512u; }

