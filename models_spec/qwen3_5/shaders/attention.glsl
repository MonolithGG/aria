// Full causal GQA attention: 8 Q heads, 2 KV heads (4 Q heads per KV head), head_dim=256.
void main() {
    uint h=group/param, part=group%param;
    uint kv_h=h>>2u;
    vec4 q=read4(Q+256u*h+4u*lid)*(1.0/16.0);
    float peak=-3.402823e38, sum=0.0;
    vec4 result=vec4(0.0);
    for(uint j=part;j<=pos;j+=param) {
        uint k_off=kv(j)+kv_h*256u+4u*lid;
        float score=subgroupAdd(dot(q,read4(k_off)));
        float next=max(peak,score);
        float old=exp(peak-next), gain=exp(score-next);
        result=result*old+read4(k_off+512u)*gain;
        sum=sum*old+gain;
        peak=next;
    }
    uint offset=PART+STRIDE*group;
    put4(offset+lid*4u,result);
    if(lid==0u) { s[offset+256u]=peak; s[offset+257u]=sum; }
}
