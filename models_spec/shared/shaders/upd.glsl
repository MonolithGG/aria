// High-occupancy register-streamed fused gate+up+activation decode kernel (2 pairs = 4 rows per lane).
// Compile defs: BITS (4/8/16), LANES (16/32/64).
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
 uint rows=p[5], width=p[2], src=p[3], dst=p[4];
 uint rp0=(group*(64u/LANES)+sub)*2u;
 if(rp0>=rows) return;
 uint rp1=min(rp0+1u,rows-1u);
 uint g0=2u*rp0, u0=g0+1u, g1=2u*rp1, u1=g1+1u;
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
 uint wg0=p[0]+g0*wstride, wu0=p[0]+u0*wstride, wg1=p[0]+g1*wstride, wu1=p[0]+u1*wstride;
#if BITS==4
 uint scstride=width>>6u;
 uint sg0=p[1]+g0*scstride, su0=p[1]+u0*scstride, sg1=p[1]+g1*scstride, su1=p[1]+u1*scstride;
#endif

 float ag0=0.0, au0=0.0, ag1=0.0, au1=0.0;
#if BITS==8
 float sumx=0.0;
#endif

 for(uint i=lane*8u;i<width;i+=LANES*8u){
  vec4 a=read4(src+i), b=read4(src+i+4u);
#if BITS==4
  uint wi=i>>3u, si=i>>6u;
  uint x0=w[wg0+wi], x1=w[wu0+wi], x2=w[wg1+wi], x3=w[wu1+wi];
  float sc0=wf(sg0+si), sc1=wf(su0+si), sc2=wf(sg1+si), sc3=wf(su1+si);
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w));
  ag0+=(dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x0>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc0;
  au0+=(dot(a,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x1>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc1;
  ag1+=(dot(a,unpackUnorm4x8(x2&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x2>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc2;
  au1+=(dot(a,unpackUnorm4x8(x3&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x3>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc3;
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  uvec2 x0=uvec2(w[wg0+wi],w[wg0+wi+1u]), x1=uvec2(w[wu0+wi],w[wu0+wi+1u]);
  uvec2 x2=uvec2(w[wg1+wi],w[wg1+wi+1u]), x3=uvec2(w[wu1+wi],w[wu1+wi+1u]);
  ag0+=dot(a,unpackUnorm4x8(x0.x)*255.0)+dot(b,unpackUnorm4x8(x0.y)*255.0);
  au0+=dot(a,unpackUnorm4x8(x1.x)*255.0)+dot(b,unpackUnorm4x8(x1.y)*255.0);
  ag1+=dot(a,unpackUnorm4x8(x2.x)*255.0)+dot(b,unpackUnorm4x8(x2.y)*255.0);
  au1+=dot(a,unpackUnorm4x8(x3.x)*255.0)+dot(b,unpackUnorm4x8(x3.y)*255.0);
#else
  uint wi=i>>1u;
  vec4 ev=vec4(a.xz,b.xz), od=vec4(a.yw,b.yw);
  uvec4 z0=uvec4(w[wg0+wi],w[wg0+wi+1u],w[wg0+wi+2u],w[wg0+wi+3u]);
  uvec4 z1=uvec4(w[wu0+wi],w[wu0+wi+1u],w[wu0+wi+2u],w[wu0+wi+3u]);
  uvec4 z2=uvec4(w[wg1+wi],w[wg1+wi+1u],w[wg1+wi+2u],w[wg1+wi+3u]);
  uvec4 z3=uvec4(w[wu1+wi],w[wu1+wi+1u],w[wu1+wi+2u],w[wu1+wi+3u]);
  ag0+=dot(ev,uintBitsToFloat(z0<<16u))+dot(od,uintBitsToFloat(z0&0xffff0000u));
  au0+=dot(ev,uintBitsToFloat(z1<<16u))+dot(od,uintBitsToFloat(z1&0xffff0000u));
  ag1+=dot(ev,uintBitsToFloat(z2<<16u))+dot(od,uintBitsToFloat(z2&0xffff0000u));
  au1+=dot(ev,uintBitsToFloat(z3<<16u))+dot(od,uintBitsToFloat(z3&0xffff0000u));
#endif
 }

#if BITS==8
 float subx=128.0*sumx;
 ag0-=subx; au0-=subx; ag1-=subx; au1-=subx;
#endif

 ag0=reduceLanes(ag0); au0=reduceLanes(au0);
 ag1=reduceLanes(ag1); au1=reduceLanes(au1);
 if(lane==0u){
#if BITS==8
  ag0*=wf(p[1]+g0); au0*=wf(p[1]+u0); ag1*=wf(p[1]+g1); au1*=wf(p[1]+u1);
#endif
  float gate0=p[6]==1u?ag0*sig(ag0):0.5*ag0*(1.0+tanh_gelu(ag0));
  s[dst+rp0]=gate0*au0;
  if(rp0+1u<rows){
   float gate1=p[6]==1u?ag1*sig(ag1):0.5*ag1*(1.0+tanh_gelu(ag1));
   s[dst+rp0+1u]=gate1*au1;
  }
 }
}
