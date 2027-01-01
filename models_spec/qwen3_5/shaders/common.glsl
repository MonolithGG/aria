// Aria Qwen3.5-2B storage ABI. Offsets in 32-bit words, activations and KV in FP32.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x=64) in;
layout(std430,binding=0) readonly restrict buffer Weights { uint w[]; };
layout(std430,binding=1) restrict buffer State { float s[]; };
layout(std430,binding=2) restrict buffer Control { uint t[]; };
layout(push_constant) uniform Params { uint layer,cache,param,extra; };

// Per-token scratch slice (8 slices for 8-token chunked prefill).
// H:2048, N:2048, Q:8256, ATT:2048, TMP:2048, F:6144, PART:8*32*260=66560 -> STEP=89152
const uint STEP=89152u,LOGITS=8u*STEP,VOCAB=248320u,MAXIMA=LOGITS+VOCAB;
#define H (gl_WorkGroupID.y*STEP)
#define N (H+2048u)
#define Q (H+4096u)
#define ATT (H+12352u)
#define TMP (H+14400u)
#define F (H+16448u)
#define PART (H+22592u)
const uint PREFIX=16u,STRIDE=260u;
#define lid gl_LocalInvocationID.x
#define group gl_WorkGroupID.x
#define base (32u+layer*24u)
#define pos (t[0]+gl_WorkGroupID.y)
float wf(uint i) { return uintBitsToFloat(w[i]); }
vec4 weight4(uint i) { return vec4(wf(i),wf(i+1u),wf(i+2u),wf(i+3u)); }
vec4 read4(uint i) { return vec4(s[i],s[i+1u],s[i+2u],s[i+3u]); }
void put4(uint i,vec4 v) { s[i]=v.x; s[i+1u]=v.y; s[i+2u]=v.z; s[i+3u]=v.w; }
float rs(float sum,uint width) { return inversesqrt(subgroupAdd(sum)/float(width)+1e-6); }
uint kv(uint position) { return cache+position*1024u; }
