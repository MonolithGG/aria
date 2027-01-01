// Re-score 3880 interleaved candidates (3880*64 = 248320) using BF16 embed_tokens.
void main() {
    uint row=group+3880u*lid;
    float score=s[LOGITS+row];
    float best=subgroupMax(score);
    uint winner=subgroupMin(score==best?row:0xffffffffu);
    uint off=w[8]+min(winner,VOCAB-1u)*1024u;
    float acc=0.0;
    for(uint j=0u;j<8u;j++) {
        uint i=lid*4u+j*256u;
        acc+=dot(values(off,i),read4(N+i)*weight4(w[9]+i));
    }
    float exact=subgroupAdd(acc);
    if(lid==0u) {
        s[MAXIMA+2u*group]=exact;
        s[MAXIMA+2u*group+1u]=float(winner);
    }
}
