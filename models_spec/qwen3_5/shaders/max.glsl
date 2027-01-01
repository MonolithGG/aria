#ifdef FINAL
shared uint recent[64];
#endif
void main() {
    float best=-3.402823e38;
    uint id=0xffffffffu;
#ifdef FINAL
    float rep=uintBitsToFloat(t[1]);
    uint win=min(t[2],min(pos+1u,64u));
    float temp=uintBitsToFloat(t[3]);
    float minp=uintBitsToFloat(t[4]);
    uint seed=t[5];
    bool useRep=(rep>1.0 && win>0u);
    if(useRep && lid<win) recent[lid]=t[PREFIX+(pos+1u-win)+lid];
    barrier();
    if(useRep && lid<win) {
        uint tok=recent[lid];
        bool first=true;
        for(uint k=0u;k<lid;k++) {
            if(recent[k]==tok) { first=false; break; }
        }
        if(first) {
            uint g=(param==3880u)?(tok%3880u):(tok>>8u);
            if(uint(s[MAXIMA+2u*g+1u])==tok) {
                float v=s[MAXIMA+2u*g];
                s[MAXIMA+2u*g]=(v>0.0)?(v/rep):(v*rep);
            }
        }
    }
    memoryBarrierBuffer();
    barrier();
    for(uint j=lid;j<param;j+=64u) {
        float v=s[MAXIMA+2u*j];
        uint i=uint(s[MAXIMA+2u*j+1u]);
        if(v>best || (v==best && i<id)) {best=v;id=i;}
    }
    float top=subgroupMax(best);
    if(temp>0.0) {
        float cutoff=(minp>0.0)?(top+temp*log(minp)):-3.402823e38;
        best=-3.402823e38;
        id=0xffffffffu;
        for(uint j=lid;j<param;j+=64u) {
            float v=s[MAXIMA+2u*j];
            if(v>=cutoff) {
                uint i=uint(s[MAXIMA+2u*j+1u]);
                uint h=seed^(pos*0x9e3779b9u)^(i*0x85ebca6bu);
                h^=h>>16; h*=0x7feb352du;
                h^=h>>15; h*=0x846ca68bu;
                h^=h>>16;
                float u=(float(h>>8)+0.5)*(1.0/16777216.0);
                float g=v/temp-log(-log(u));
                if(g>best || (g==best && i<id)) {best=g;id=i;}
            }
        }
        top=subgroupMax(best);
    }
    uint winner=subgroupMin(best==top?id:0xffffffffu);
    if(lid==0u) {
        uint next=pos+1u;
        t[PREFIX+next]=winner;
        t[0]=next;
    }
#else
    for(uint j=0u;j<4u;j++) {
        uint i=group*256u+j*64u+lid;
        float v=s[LOGITS+i];
        if(v>best) {best=v;id=i;}
    }
    float top=subgroupMax(best);
    uint winner=subgroupMin(best==top?id:0xffffffffu);
    if(lid==0u) {
        s[MAXIMA+2u*group]=top;
        s[MAXIMA+2u*group+1u]=float(winner);
    }
#endif
}
