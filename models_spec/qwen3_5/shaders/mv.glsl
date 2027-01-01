// High-throughput wave64 matrix-vector kernel for Qwen3.5-2B.
// Processes 8 elements per lane per step (halving Q4 weight & scale loads, doubling MLP).
void main() {
    uint row=(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x)*(64u/LANES)+(lid/LANES);
    uint lane=lid&(LANES-1u);
    uint idx=KIND==4 ? 1u : (base+8u+2u*KIND);
    uint weights=w[idx]+row*(WIDTH*BITS/32u);
    uint x=(KIND==4 ? 2048u : (KIND==1 ? ATT : (KIND==3 ? F : N)));
    float acc=0.0;
#if KIND==2
    float up=0.0;
    uint up_off=weights+6144u*(WIDTH*BITS/32u);
#endif
    for(uint step=0u;step<WIDTH/(8u*LANES);step++) {
        uint i=(lane+step*LANES)*8u;
        vec4 x0=read4(x+i);
        vec4 x1=read4(x+i+4u);
#if BITS==4
        uint p0=w[weights+i/8u];
        vec4 w0_lo=unpackUnorm4x8(p0&0x0f0f0f0fu)*255.0-8.0;
        vec4 w0_hi=unpackUnorm4x8((p0>>4u)&0x0f0f0f0fu)*255.0-8.0;
        float d0=dot(w0_lo,x0)+dot(w0_hi,x1);
#if KIND!=4
        uint sc=w[idx+1u]+(row*WIDTH+i)/64u;
        acc+=d0*wf(sc);
#else
        acc+=d0;
#endif
#if KIND==2
        uint p1=w[up_off+i/8u];
        vec4 w1_lo=unpackUnorm4x8(p1&0x0f0f0f0fu)*255.0-8.0;
        vec4 w1_hi=unpackUnorm4x8((p1>>4u)&0x0f0f0f0fu)*255.0-8.0;
        up+=(dot(w1_lo,x0)+dot(w1_hi,x1))*wf(sc+6144u*WIDTH/64u);
#endif
#else
        acc+=dot(values(weights,i),x0)+dot(values(weights,i+4u),x1);
#if KIND==2
        up+=dot(values(up_off,i),x0)+dot(values(up_off,i+4u),x1);
#endif
#endif
    }
    for(uint r=LANES/2u;r>0u;r>>=1u) {
        acc+=subgroupShuffleXor(acc,r);
#if KIND==2
        up+=subgroupShuffleXor(up,r);
#endif
    }
    if(lane==0u) {
        float y=acc*scaleAt(w[idx+1u],row);
#if KIND==2
        float silu=y/(1.0+exp(-y));
        s[F+row]=silu*(up*scaleAt(w[idx+1u],6144u+row));
#elif KIND==0
        s[Q+row]=y;
#elif KIND==4
        s[LOGITS+row]=y;
#else
        s[TMP+row]=y;
#endif
    }
}
