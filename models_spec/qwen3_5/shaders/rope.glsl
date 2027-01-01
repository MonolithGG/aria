// 8 Q heads (groups 0..7) + 2 K heads (groups 8..9), head_dim=256, partial RoPE (rotary_dim=64).
void main() {
    uint h=group;
    bool isK=(h>=8u);
    uint kh=h-8u;
    uint src=Q+256u*h+lid;
    vec4 v=vec4(s[src],s[src+64u],s[src+128u],s[src+192u]);
    uint norm=w[base+(isK?4u:3u)]+lid;
    v*=rs(dot(v,v),256u);
    v*=vec4(wf(norm),wf(norm+64u),wf(norm+128u),wf(norm+192u));
    // Partial RoPE on first 64 dims (v.x), split-half via subgroupShuffleXor(32).
    float mate=subgroupShuffleXor(v.x,32u);
    uint table=w[base+5u]+64u*pos+(lid&31u);
    float c=wf(table), sn=wf(table+32u);
    v.x=(lid<32u)?(v.x*c-mate*sn):(v.x*c+mate*sn);
    uint dst=isK ? (kv(pos)+kh*256u+lid) : src;
    s[dst]=v.x; s[dst+64u]=v.y; s[dst+128u]=v.z; s[dst+192u]=v.w;
    if(isK) {
        put4(kv(pos)+512u+kh*256u+4u*lid,read4(Q+2560u+kh*256u+4u*lid));
    }
}
