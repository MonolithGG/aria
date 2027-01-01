// Eight causal prompt positions share each projection weight load.
void main() {
    uint row=gl_GlobalInvocationID.x/LANES;
    uint lane=lid&(LANES-1u);
    uint idx=base+8u+2u*KIND;
    uint weights=w[idx]+row*(WIDTH*BITS/32u);
    uint x=(KIND==1 ? ATT : (KIND==3 ? F : N));
    float acc[8],up[8];
    for(int j=0;j<8;j++) {acc[j]=0.0; up[j]=0.0;}
    for(uint i=4u*lane;i<WIDTH;i+=4u*LANES) {
        vec4 w0=values(weights,i);
#if KIND==2
        vec4 w1=values(weights+6144u*(WIDTH*BITS/32u),i);
#endif
#if BITS==4
        uint scale=w[idx+1u]+(row*WIDTH+i)/64u;
        w0*=wf(scale);
#if KIND==2
        w1*=wf(scale+6144u*WIDTH/64u);
#endif
#endif
        for(uint j=0;j<8;j++) {
            vec4 input4=read4(x+i+j*STEP);
            acc[j]+=dot(w0,input4);
#if KIND==2
            up[j]+=dot(w1,input4);
#endif
        }
    }
    for(uint j=0;j<8;j++) {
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
