void main() {
    float best=-3.402823e38;
    uint id=0xffffffffu;
#ifdef FINAL
    for(uint j=lid;j<param;j+=64) {
        float v=s[MAXIMA+2*j];
        uint i=uint(s[MAXIMA+2*j+1]);
        if(v>best || (v==best && i<id)) {best=v;id=i;}
    }
#else
    for(uint j=0;j<4;j++) {
        uint i=group*256+j*64+lid;
        float v=s[LOGITS+i];
        if(v>best) {best=v;id=i;}
    }
#endif
    float top=subgroupMax(best);
    uint winner=subgroupMin(best==top?id:0xffffffffu);
    if(lid==0) {
#ifdef FINAL
        uint next=pos+1;
        t[PREFIX+next]=winner;
        t[0]=next;
#else
        s[MAXIMA+2*group]=top;
        s[MAXIMA+2*group+1]=float(winner);
#endif
    }
}
