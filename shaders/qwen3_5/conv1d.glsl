// Causal depthwise Conv1D (kernel_size=4, 6144 channels) + SiLU.
// Processes `param` sequential positions (1 for decode, 8 for chunked prefill).
void main() {
    uint c=group*64u+lid;
    vec4 cw=weight4(w[base+3u]+c*4u);
    uint st=cache+c*3u;
    float s0=0.0,s1=0.0,s2=0.0;
    if(t[0]>0u) {
        s0=s[st]; s1=s[st+1u]; s2=s[st+2u];
    }
    for(uint step=0u;step<param;step++) {
        uint off=step*STEP+Q+c;
        float x=s[off];
        float y=cw.x*s0+cw.y*s1+cw.z*s2+cw.w*x;
        s[off]=y/(1.0+exp(-y));
        s0=s1; s1=s2; s2=x;
    }
    s[st]=s0; s[st+1u]=s1; s[st+2u]=s2;
}
