// Merge split-K attention partitions and apply fused output sigmoid gate (Q + 3072).
void main() {
    uint count=min(param,pos+1u);
    uint start=PART+group*param*STRIDE;
    float peak=subgroupMax(lid<count ? s[start+STRIDE*lid+256u] : -3.402823e38);
    float total=0.0;
    vec4 result=vec4(0.0);
    for(uint i=0u;i<count;i++) {
        uint a=start+STRIDE*i;
        float f=exp(s[a+256u]-peak);
        result+=read4(a+4u*lid)*f;
        total+=s[a+257u]*f;
    }
    vec4 gate=read4(Q+3072u+256u*group+4u*lid);
    vec4 sig=1.0/(1.0+exp(-gate));
    put4(ATT+256u*group+4u*lid,(result/total)*sig);
}
