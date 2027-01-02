// High-occupancy single-pair (gate+up = 2 rows) sequential decode kernel (ELEMS=8/16, optional FIXED_WIDTH).
float tanh_gelu(float v){return tanh(clamp(.7978845608*v*(1.+.044715*v*v),-10.,10.));}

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
 uint rows=p[5], src=p[3], dst=p[4];
#ifdef FIXED_WIDTH
 const uint width=FIXED_WIDTH;
 const uint STEPS=FIXED_WIDTH/(LANES*ELEMS);
#else
 uint width=p[2];
 uint STEPS=width/(LANES*ELEMS);
#endif
 uint rp=group*(64u/LANES)+sub;
 if(rp>=rows) return;
 uint g=2u*rp, u=g+1u;
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
 uint wg=p[0]+g*wstride, wu=p[0]+u*wstride;
#if BITS==4
 uint scstride=width>>6u;
 uint sg=p[1]+g*scstride, su=p[1]+u*scstride;
#endif
 float ag=0.0, au=0.0;
#if BITS==8
 float sumx=0.0;
#endif

 for(uint step=0u;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if ELEMS==8
  vec4 a=read4(src+i), b=read4(src+i+4u);
#if BITS==4
  uint wi=i>>3u, si=i>>6u;
  uint xg=w[wg+wi], xu=w[wu+wi];
  float scg=wf(sg+si), scu=wf(su+si);
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w));
  ag+=(dot(a,unpackUnorm4x8(xg&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((xg>>4u)&0x0f0f0f0fu)*255.0)+sab)*scg;
  au+=(dot(a,unpackUnorm4x8(xu&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((xu>>4u)&0x0f0f0f0fu)*255.0)+sab)*scu;
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  uvec2 xg=uvec2(w[wg+wi],w[wg+wi+1u]), xu=uvec2(w[wu+wi],w[wu+wi+1u]);
  ag+=dot(a,unpackUnorm4x8(xg.x)*255.0)+dot(b,unpackUnorm4x8(xg.y)*255.0);
  au+=dot(a,unpackUnorm4x8(xu.x)*255.0)+dot(b,unpackUnorm4x8(xu.y)*255.0);
#else
  uint wi=i>>1u;
  vec4 ev=vec4(a.xz,b.xz), od=vec4(a.yw,b.yw);
  uvec4 zg=uvec4(w[wg+wi],w[wg+wi+1u],w[wg+wi+2u],w[wg+wi+3u]);
  uvec4 zu=uvec4(w[wu+wi],w[wu+wi+1u],w[wu+wi+2u],w[wu+wi+3u]);
  ag+=dot(ev,uintBitsToFloat(zg<<16u))+dot(od,uintBitsToFloat(zg&0xffff0000u));
  au+=dot(ev,uintBitsToFloat(zu<<16u))+dot(od,uintBitsToFloat(zu&0xffff0000u));
#endif
#else
  vec4 a=read4(src+i), b=read4(src+i+4u), c=read4(src+i+8u), d=read4(src+i+12u);
#if BITS==4
  uint wi=i>>3u, si=i>>6u;
  uvec2 xg=uvec2(w[wg+wi],w[wg+wi+1u]), xu=uvec2(w[wu+wi],w[wu+wi+1u]);
  float scg=wf(sg+si), scu=wf(su+si);
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w)+(c.x+c.y)+(c.z+c.w)+(d.x+d.y)+(d.z+d.w));
  ag+=(dot(a,unpackUnorm4x8(xg.x&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((xg.x>>4u)&0x0f0f0f0fu)*255.0)
      +dot(c,unpackUnorm4x8(xg.y&0x0f0f0f0fu)*255.0)+dot(d,unpackUnorm4x8((xg.y>>4u)&0x0f0f0f0fu)*255.0)+sab)*scg;
  au+=(dot(a,unpackUnorm4x8(xu.x&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((xu.x>>4u)&0x0f0f0f0fu)*255.0)
      +dot(c,unpackUnorm4x8(xu.y&0x0f0f0f0fu)*255.0)+dot(d,unpackUnorm4x8((xu.y>>4u)&0x0f0f0f0fu)*255.0)+sab)*scu;
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w)+(c.x+c.y)+(c.z+c.w)+(d.x+d.y)+(d.z+d.w);
  uvec4 xg=uvec4(w[wg+wi],w[wg+wi+1u],w[wg+wi+2u],w[wg+wi+3u]);
  uvec4 xu=uvec4(w[wu+wi],w[wu+wi+1u],w[wu+wi+2u],w[wu+wi+3u]);
  ag+=dot(a,unpackUnorm4x8(xg.x)*255.0)+dot(b,unpackUnorm4x8(xg.y)*255.0)
     +dot(c,unpackUnorm4x8(xg.z)*255.0)+dot(d,unpackUnorm4x8(xg.w)*255.0);
  au+=dot(a,unpackUnorm4x8(xu.x)*255.0)+dot(b,unpackUnorm4x8(xu.y)*255.0)
     +dot(c,unpackUnorm4x8(xu.z)*255.0)+dot(d,unpackUnorm4x8(xu.w)*255.0);
#else
  uint wi=i>>1u;
  vec4 ev0=vec4(a.xz,b.xz), od0=vec4(a.yw,b.yw), ev1=vec4(c.xz,d.xz), od1=vec4(c.yw,d.yw);
  uvec4 zg0=uvec4(w[wg+wi],w[wg+wi+1u],w[wg+wi+2u],w[wg+wi+3u]);
  uvec4 zu0=uvec4(w[wu+wi],w[wu+wi+1u],w[wu+wi+2u],w[wu+wi+3u]);
  uvec4 zg1=uvec4(w[wg+wi+4u],w[wg+wi+5u],w[wg+wi+6u],w[wg+wi+7u]);
  uvec4 zu1=uvec4(w[wu+wi+4u],w[wu+wi+5u],w[wu+wi+6u],w[wu+wi+7u]);
  ag+=dot(ev0,uintBitsToFloat(zg0<<16u))+dot(od0,uintBitsToFloat(zg0&0xffff0000u))
     +dot(ev1,uintBitsToFloat(zg1<<16u))+dot(od1,uintBitsToFloat(zg1&0xffff0000u));
  au+=dot(ev0,uintBitsToFloat(zu0<<16u))+dot(od0,uintBitsToFloat(zu0&0xffff0000u))
     +dot(ev1,uintBitsToFloat(zu1<<16u))+dot(od1,uintBitsToFloat(zu1&0xffff0000u));
#endif
#endif
 }
#if BITS==8
 float subx=128.0*sumx;
 ag-=subx; au-=subx;
#endif
 ag=reduceLanes(ag); au=reduceLanes(au);
 if(lane==0u){
#if BITS==8
  ag*=wf(p[1]+g); au*=wf(p[1]+u);
#endif
  float gate=p[6]==1u?ag*sig(ag):0.5*ag*(1.0+tanh_gelu(ag));
  s[dst+rp]=gate*au;
 }
}
