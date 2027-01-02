// High-occupancy single-row-per-lane sequential multi-destination decode projection (ELEMS=8/16).
float reduceLanes(float v){
#if LANES==64
 return subgroupAdd(v);
#elif LANES==32
 v+=subgroupShuffleXor(v,16u); v+=subgroupShuffleXor(v,8u);
 v+=subgroupShuffleXor(v,4u);  v+=subgroupShuffleXor(v,2u);
 v+=subgroupShuffleXor(v,1u);  return v;
#else
 v+=subgroupShuffleXor(v,8u);  v+=subgroupShuffleXor(v,4u);
 v+=subgroupShuffleXor(v,2u);  v+=subgroupShuffleXor(v,1u);
 return v;
#endif
}

void main(){
 uint lane=lid&(LANES-1u), sub=lid/LANES;
 uint rows=p[13], width=p[2], src=p[3];
 uint row=group*(64u/LANES)+sub;
 if(row>=rows) return;
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
 uint w0=p[0]+row*wstride;
#if BITS==4
 uint s0=p[1]+row*(width>>6u);
#endif
 float acc=0.0;
#if BITS==8
 float sumx=0.0;
#endif
 for(uint i=lane*ELEMS;i<width;i+=LANES*ELEMS){
#if ELEMS==8
  vec4 a=read4(src+i), b=read4(src+i+4u);
#if BITS==4
  uint x=w[w0+(i>>3u)];
  float sc=wf(s0+(i>>6u));
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w));
  acc+=(dot(a,unpackUnorm4x8(x&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc;
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  uvec2 x=uvec2(w[w0+wi],w[w0+wi+1u]);
  acc+=dot(a,unpackUnorm4x8(x.x)*255.0)+dot(b,unpackUnorm4x8(x.y)*255.0);
#else
  uint wi=i>>1u;
  uvec4 z=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
  acc+=dot(vec4(a.xz,b.xz),uintBitsToFloat(z<<16u))+dot(vec4(a.yw,b.yw),uintBitsToFloat(z&0xffff0000u));
#endif
#else
  vec4 a=read4(src+i), b=read4(src+i+4u), c=read4(src+i+8u), d=read4(src+i+12u);
#if BITS==4
  uint wi=i>>3u;
  uvec2 x=uvec2(w[w0+wi],w[w0+wi+1u]);
  float sc=wf(s0+(i>>6u));
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w)+(c.x+c.y)+(c.z+c.w)+(d.x+d.y)+(d.z+d.w));
  acc+=(dot(a,unpackUnorm4x8(x.x&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x.x>>4u)&0x0f0f0f0fu)*255.0)
       +dot(c,unpackUnorm4x8(x.y&0x0f0f0f0fu)*255.0)+dot(d,unpackUnorm4x8((x.y>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc;
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w)+(c.x+c.y)+(c.z+c.w)+(d.x+d.y)+(d.z+d.w);
  uvec4 x=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
  acc+=dot(a,unpackUnorm4x8(x.x)*255.0)+dot(b,unpackUnorm4x8(x.y)*255.0)
      +dot(c,unpackUnorm4x8(x.z)*255.0)+dot(d,unpackUnorm4x8(x.w)*255.0);
#else
  uint wi=i>>1u;
  uvec4 z0=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
  uvec4 z1=uvec4(w[w0+wi+4u],w[w0+wi+5u],w[w0+wi+6u],w[w0+wi+7u]);
  acc+=dot(vec4(a.xz,b.xz),uintBitsToFloat(z0<<16u))+dot(vec4(a.yw,b.yw),uintBitsToFloat(z0&0xffff0000u))
      +dot(vec4(c.xz,d.xz),uintBitsToFloat(z1<<16u))+dot(vec4(c.yw,d.yw),uintBitsToFloat(z1&0xffff0000u));
#endif
#endif
 }
#if BITS==8
 acc-=128.0*sumx;
#endif
 acc=reduceLanes(acc);
 if(lane==0u){
#if BITS==8
  acc*=wf(p[1]+row);
#endif
  uint gr=p[4]+row, l0=p[5], l1=p[6], l2=p[7], dst;
  if(gr<l0) dst=p[9]+gr;
  else if(gr<l0+l1) dst=p[10]+gr-l0;
  else if(gr<l0+l1+l2) dst=p[11]+gr-l0-l1;
  else dst=p[12]+gr-l0-l1-l2;
  s[dst]=acc;
 }
}
