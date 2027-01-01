// Matrix rows are split across a power-of-two number of lanes within one wave.
void main() {
    uint row=gl_GlobalInvocationID.x/LANES;
    uint lane=lid&(LANES-1);
    uint idx=KIND==4 ? 1u:base+6+2*KIND;
    uint weights=w[idx]+row*(WIDTH*BITS/32);
    uint x=(KIND==1 ? ATT : (KIND==3 ? F:N));
    float acc=0.0;
#if KIND==2
    float up=0.0;
#endif
    for(uint step=0;step<(WIDTH+4*LANES-1)/(4*LANES);step++) {
        uint i=(lane+step*LANES)*4;
#if WIDTH % (4*LANES) != 0
        if(i>=WIDTH) continue;
#endif
        vec4 input4=read4(x+i);
#if BITS==4 && KIND!=4
        uint scale=w[idx+1]+(row*WIDTH+i)/64;
        acc+=dot(values(weights,i),input4)*wf(scale);
#else
        acc+=dot(values(weights,i),input4);
#endif
#if KIND==2
#if BITS==4
        up+=dot(values(weights+2048*(WIDTH*BITS/32),i),input4)*wf(scale+2048*WIDTH/64);
#else
        up+=dot(values(weights+2048*(WIDTH*BITS/32),i),input4);
#endif
#endif
    }
    for(uint r=LANES/2;r>0;r>>=1) {
        acc+=subgroupShuffleXor(acc,r);
#if KIND==2
        up+=subgroupShuffleXor(up,r);
#endif
    }
    if(lane==0) {
        float y=acc*scaleAt(w[idx+1],row);
#if KIND==2
        float gelu=0.5*y*(1.0+tanh(clamp(0.7978845608028654*y*(1.0+0.044715*y*y),-10.0,10.0)));
        s[F+row]=gelu*(up*scaleAt(w[idx+1],2048+row));
#elif KIND==0
        s[Q+row]=y;
#elif KIND==4
        s[LOGITS+row]=y;
#else
        s[TMP+row]=y;
#endif
    }
}

