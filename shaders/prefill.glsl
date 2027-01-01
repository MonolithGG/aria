// Eight causal prompt positions share each projection weight load.
// The token dimension is parallel only inside a single layer.
void main() {
    uint row=gl_GlobalInvocationID.x/LANES;
    uint lane=lid&(LANES-1);
    uint idx=base+6+2*KIND;
    uint weights=w[idx]+row*(WIDTH*BITS/32);
    uint x=(KIND==1 ? ATT : (KIND==3 ? F:N));
    float acc[8],up[8];
    for(int j=0;j<8;j++) {acc[j]=0.0; up[j]=0.0;}
    for(uint i=4*lane;i<WIDTH;i+=4*LANES) {
        vec4 w0=values(weights,i);
#if KIND==2
        vec4 w1=values(weights+2048*(WIDTH*BITS/32),i);
#endif
#if BITS==4
        uint scale=w[idx+1]+(row*WIDTH+i)/64;
        w0*=wf(scale);
#if KIND==2
        w1*=wf(scale+2048*WIDTH/64);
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
        for(uint r=LANES/2;r>0;r>>=1) {
            a+=subgroupShuffleXor(a,r);
#if KIND==2
            b+=subgroupShuffleXor(b,r);
#endif
        }
        if(lane==0) {
            float y=a*scaleAt(w[idx+1],row);
#if KIND==2
            float gelu=0.5*y*(1.0+tanh(clamp(0.7978845608028654*y*(1.0+0.044715*y*y),-10.0,10.0)));
            s[j*STEP+F+row]=gelu*(b*scaleAt(w[idx+1],2048+row));
#elif KIND==0
            s[j*STEP+Q+row]=y;
#else
            s[j*STEP+TMP+row]=y;
#endif
        }
    }
}
