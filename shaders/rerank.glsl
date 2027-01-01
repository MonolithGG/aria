// Re-score one candidate per group using the original BF16 embedding.
// Undo the output-channel scaling applied by the packer.
void main() {
    uint row=group+4096*lid;
    float score=s[LOGITS+row];
    float best=subgroupMax(score);
    uint winner=subgroupMin(score==best?row:0xffffffffu);
    uint off=w[8]+min(winner,262143u)*320u;
    float acc=0;
    for(uint j=0;j<3;j++) {
        uint i=lid*4+j*256;
        if(i<640) acc+=dot(values(off,i),read4(N+i)*weight4(w[9]+i));
    }
    float exact=subgroupAdd(acc);
    if(lid==0) {
        s[MAXIMA+2*group]=exact;
        s[MAXIMA+2*group+1]=float(winner);
    }
}
