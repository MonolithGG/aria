// Eight causal prompt positions share each projection weight load.
// BITS==4 uses 8-wide Q4 unpacking (halving weight & scale reads).
void main() {
    uint row=gl_GlobalInvocationID.x/LANES;
    uint lane=lid&(LANES-1u);
    uint idx=base+8u+2u*KIND;
    uint weights=w[idx]+row*(WIDTH*BITS/32u);
    uint x=(KIND==1 ? ATT : (KIND==3 ? F : N));
    float acc[8],up[8];
    for(int j=0;j<8;j++) {acc[j]=0.0; up[j]=0.0;}
#if KIND==2
    uint up_off=weights+6144u*(WIDTH*BITS/32u);
#endif
#if BITS==4
    for(uint i=8u*lane;i<WIDTH;i+=8u*LANES) {
        uint sc=w[idx+1u]+(row*WIDTH+i)/64u;
        float s0=wf(sc);
        uint p0=w[weights+i/8u];
        vec4 w0_lo=(unpackUnorm4x8(p0&0x0f0f0f0fu)*255.0-8.0)*s0;
        vec4 w0_hi=(unpackUnorm4x8((p0>>4u)&0x0f0f0f0fu)*255.0-8.0)*s0;
#if KIND==2
        float s1=wf(sc+6144u*WIDTH/64u);
        uint p1=w[up_off+i/8u];
        vec4 w1_lo=(unpackUnorm4x8(p1&0x0f0f0f0fu)*255.0-8.0)*s1;
        vec4 w1_hi=(unpackUnorm4x8((p1>>4u)&0x0f0f0f0fu)*255.0-8.0)*s1;
#endif
        for(uint j=0u;j<8u;j++) {
            vec4 x0=read4(x+i+j*STEP);
            vec4 x1=read4(x+i+4u+j*STEP);
            acc[j]+=dot(w0_lo,x0)+dot(w0_hi,x1);
#if KIND==2
            up[j]+=dot(w1_lo,x0)+dot(w1_hi,x1);
#endif
        }
    }
#else
    for(uint i=4u*lane;i<WIDTH;i+=4u*LANES) {
        vec4 w0=values(weights,i);
#if KIND==2
        vec4 w1=values(up_off,i);
#endif
        for(uint j=0u;j<8u;j++) {
            vec4 input4=read4(x+i+j*STEP);
            acc[j]+=dot(w0,input4);
#if KIND==2
            up[j]+=dot(w1,input4);
#endif
        }
    }
#endif
    for(uint j=0u;j<8u;j++) {
        float a=acc[j],b=up[j];
        for(uint r=LANES/2u;r>0u;r>>=1u) {
            a+=subgroupShuffleXor(a,r);
#if KIND==2
            b+=subgroupShuffleXor(b,r);
#endif
        }
        if(lane==0u) {
            float y=a*scaleAt(w[idx+1u],row);
#if KIND==2
            float silu=y/(1.0+exp(-y));
            s[j*STEP+F+row]=silu*(b*scaleAt(w[idx+1u],6144u+row));
#elif KIND==0
            s[j*STEP+Q+row]=y;
#else
            s[j*STEP+TMP+row]=y;
#endif
        }
    }
}
