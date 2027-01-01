void main() {
    uint count=min(param,pos+1);
    uint start=PART+group*param*STRIDE;
    float peak=subgroupMax(lid<count ? s[start+STRIDE*lid+256] : -3.402823e38);
    float total=0;
    vec4 result=vec4(0);
    for(uint i=0;i<count;i++) {
        uint a=start+STRIDE*i;
        float f=exp(s[a+256]-peak);
        result+=read4(a+4*lid)*f;
        total+=s[a+257]*f;
    }
    put4(ATT+256*group+4*lid,result/total);
}
