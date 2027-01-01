// Split the context across waves. Each partition maintains a stable online softmax.
void main() {
    uint h=group/param, part=group%param;
    uint first=globalLayer ? 0 : max(int(pos)-511,0);
    vec4 q=read4(Q+256*h+4*lid)*(1.0/16.0);
    float peak=-3.402823e38, sum=0.0;
    vec4 result=vec4(0);
    for(uint j=first+part;j<=pos;j+=param) {
        uint a=kv(j)+4*lid;
        float score=subgroupAdd(dot(q,read4(a)));
        float next=max(peak,score);
        float old=exp(peak-next),gain=exp(score-next);
        result=result*old+read4(a+256)*gain;
        sum=sum*old+gain;
        peak=next;
    }
    uint offset=PART+STRIDE*group;
    put4(offset+lid*4,result);
    if(lid==0) {s[offset+256]=peak; s[offset+257]=sum;}
}
