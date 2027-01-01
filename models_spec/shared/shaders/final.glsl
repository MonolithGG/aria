
shared uint recent[64];

void main() {
    float best=-3.402823e38;
    uint winnerId=0xffffffffu;

    float rep=uintBitsToFloat(t[1]);
    uint win=min(t[2],min(pos+1u,64u));
    float temp=uintBitsToFloat(t[3]);
    float minp=uintBitsToFloat(t[4]);
    uint seed=t[5];
    bool useRep=(rep>1.0 && win>0u);
    if(useRep && lid<win) recent[lid]=t[16u+(pos+1u-win)+lid];
    barrier();
    if(useRep && lid<win) {
        uint tok=recent[lid];
        bool first=true;
        for(uint k=0;k<lid;k++) {
            if(recent[k]==tok) { first=false; break; }
        }
        if(first) {
            uint g=(p[1]!=0u)?(tok>>6u):((p[0]==4096u)?(tok&4095u):(tok>>8u));
            if(uint(s[MAXIMA+2u*g+1u])==tok) {
                float v=s[MAXIMA+2u*g];
                s[MAXIMA+2u*g]=(v>0.0)?(v/rep):(v*rep);
            }
        }
    }
    memoryBarrierBuffer();
    barrier();
    for(uint j=lid;j<p[0];j+=64) {
        float v=s[MAXIMA+2*j];
        uint i=uint(s[MAXIMA+2*j+1]);
        if(v>best || (v==best && i<winnerId)) {best=v;winnerId=i;}
    }
    float top=subgroupMax(best);
    if(temp>0.0) {
        float cutoff=(minp>0.0)?(top+temp*log(minp)):-3.402823e38;
        best=-3.402823e38;
        winnerId=0xffffffffu;
        for(uint j=lid;j<p[0];j+=64) {
            float v=s[MAXIMA+2*j];
            if(v>=cutoff) {
                uint i=uint(s[MAXIMA+2*j+1]);
                uint h=seed^(pos*0x9e3779b9u)^(i*0x85ebca6bu);
                h^=h>>16; h*=0x7feb352du;
                h^=h>>15; h*=0x846ca68bu;
                h^=h>>16;
                float u=(float(h>>8)+0.5)*(1.0/16777216.0);
                float g=v/temp-log(-log(u));
                if(g>best || (g==best && i<winnerId)) {best=g;winnerId=i;}
            }
        }
        top=subgroupMax(best);
    }
    uint winner=subgroupMin(best==top?winnerId:0xffffffffu);
    if(lid==0) {
        uint next=pos+1;
        t[16u+next]=winner;
        t[0]=next;
    }
}
