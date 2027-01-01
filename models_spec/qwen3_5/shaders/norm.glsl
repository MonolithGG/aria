// One wave normalizes 2048 values (32 floats = 8 vec4s per thread), fusing residual add.
void main() {
    vec4 h[8];
    float sumsq=0.0;
#ifdef EMBED
    uint id=t[PREFIX+pos];
    for(uint j=0;j<8;j++) {
        uint i=j*256u+lid*4u;
        vec4 v=values(w[8]+id*1024u,i);
        h[j]=v;
        sumsq+=dot(v,v);
    }
    uint norm=w[10];
#else
    for(uint j=0;j<8;j++) {
        uint i=j*256u+lid*4u;
        vec4 v=read4(H+i)+read4(TMP+i);
        h[j]=v;
        sumsq+=dot(v,v);
    }
    uint norm=w[base+param];
#endif
    float inv=rs(sumsq,2048u);
    for(uint j=0;j<8;j++) {
        uint i=j*256u+lid*4u;
        put4(H+i,h[j]);
        put4(N+i,(h[j]*inv)*weight4(norm+i));
    }
}
