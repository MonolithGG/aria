// One wave normalizes 640 values, optionally fusing the post-norm residual.
void main() {
    float h[10],sumsq=0;
#ifdef EMBED
    uint id=t[PREFIX+pos];
    float gain=sqrt(640.0);
    for(uint j=0;j<5;j++) {
        uint i=2*lid+j*128;
        vec4 pair=values(w[8],id*640+(i&~3u))*gain;
        vec2 v=(i&2u)==0 ? pair.xy:pair.zw;
        h[j*2]=v.x; h[j*2+1]=v.y;
        sumsq+=dot(v,v);
    }
    uint norm=w[32];
#else
    for(uint j=0;j<10;j++) {
        float v=s[TMP+j*64+lid];
        h[j]=v; sumsq+=v*v;
    }
    float factor=rs(sumsq,640);
    sumsq=0.0;
    for(uint j=0;j<10;j++) {
        uint i=j*64+lid;
        h[j]=s[H+i]+(h[j]*factor)*wf(w[base+param]+i);
        sumsq+=h[j]*h[j];
    }
    uint norm=param==1 ? w[base+2] : (layer==17 ? w[3] : w[base+16]);
#endif
    float inv=rs(sumsq,640);
    for(uint j=0;j<10;j++) {
#ifdef EMBED
        uint i=2*lid+(j>>1)*128+(j&1);
#else
        uint i=j*64+lid;
#endif
        s[H+i]=h[j];
        s[N+i]=(h[j]*inv)*wf(norm+i);
    }
}
