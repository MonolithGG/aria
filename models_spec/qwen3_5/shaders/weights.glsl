#if BITS==16
vec4 values(uint off,uint i) {
    uint a=w[off+i/2], b=w[off+i/2+1];
    return uintBitsToFloat(uvec4(a<<16,a&0xffff0000u,b<<16,b&0xffff0000u));
}
float scaleAt(uint off,uint row){return 1.0;}
#elif BITS==8
vec4 values(uint off,uint i) {return unpackUnorm4x8(w[off+i/4])*255.0-128.0;}
float scaleAt(uint off,uint row){return wf(off+row)*(1.0/127.0);}
#else
vec4 values(uint off,uint i) {
    uint packed=w[off+i/8]>>(i&4u);
    return unpackUnorm4x8(packed&0x0f0f0f0fu)*255.0-8.0;
}
float scaleAt(uint off,uint row){
#if KIND==4
    return wf(off+row)*(1.0/7.0);
#else
    return 1.0/7.0;
#endif
}
#endif
