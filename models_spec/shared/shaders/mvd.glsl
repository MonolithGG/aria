// High-occupancy register-streamed dense decode matvec (RPT rows per subgroup, zero LDS/barriers).
// Compile defs: BITS (4/8/16), LANES (16/32/64), RPT (2/4), ROW_SCALE (0/1 for BITS==4).
// Eliminates dead MoE div, ELEMS=4 duplicate reads, -8/-128 VGPR bloat, and over-unrolling!
#ifndef ROW_SCALE
#define ROW_SCALE 0
#endif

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
 uint rows=p[6], width=p[2], src=p[3], dst=p[4];
 uint r0=(group*(64u/LANES)+sub)*RPT;
 if(r0>=rows) return;
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
 uint r1=min(r0+1u,rows-1u);
 uint w0=p[0]+r0*wstride, w1=p[0]+r1*wstride;
#if RPT==4
 uint r2=min(r0+2u,rows-1u), r3=min(r0+3u,rows-1u);
 uint w2=p[0]+r2*wstride, w3=p[0]+r3*wstride;
#endif
#if BITS==4 && ROW_SCALE==0
 uint scstride=width>>6u;
 uint s0=p[1]+r0*scstride, s1=p[1]+r1*scstride;
#if RPT==4
 uint s2=p[1]+r2*scstride, s3=p[1]+r3*scstride;
#endif
#endif

 float c0=0.0, c1=0.0;
#if RPT==4
 float c2=0.0, c3=0.0;
#endif
#if (BITS==4 && ROW_SCALE==1) || BITS==8
 float sumx=0.0;
#endif

 for(uint i=lane*8u;i<width;i+=LANES*8u){
  vec4 a=read4(src+i), b=read4(src+i+4u);
#if BITS==4
  uint wi=i>>3u;
  uint x0=w[w0+wi], x1=w[w1+wi];
#if RPT==4
  uint x2=w[w2+wi], x3=w[w3+wi];
#endif
#if ROW_SCALE==1
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  c0+=dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x0>>4u)&0x0f0f0f0fu)*255.0);
  c1+=dot(a,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x1>>4u)&0x0f0f0f0fu)*255.0);
#if RPT==4
  c2+=dot(a,unpackUnorm4x8(x2&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x2>>4u)&0x0f0f0f0fu)*255.0);
  c3+=dot(a,unpackUnorm4x8(x3&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x3>>4u)&0x0f0f0f0fu)*255.0);
#endif
#else
  uint si=i>>6u;
  float sc0=wf(s0+si), sc1=wf(s1+si);
#if RPT==4
  float sc2=wf(s2+si), sc3=wf(s3+si);
#endif
  float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w));
  c0+=(dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x0>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc0;
  c1+=(dot(a,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x1>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc1;
#if RPT==4
  c2+=(dot(a,unpackUnorm4x8(x2&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x2>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc2;
  c3+=(dot(a,unpackUnorm4x8(x3&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x3>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc3;
#endif
#endif
#elif BITS==8
  uint wi=i>>2u;
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  uvec2 x0=uvec2(w[w0+wi],w[w0+wi+1u]), x1=uvec2(w[w1+wi],w[w1+wi+1u]);
#if RPT==4
  uvec2 x2=uvec2(w[w2+wi],w[w2+wi+1u]), x3=uvec2(w[w3+wi],w[w3+wi+1u]);
#endif
  c0+=dot(a,unpackUnorm4x8(x0.x)*255.0)+dot(b,unpackUnorm4x8(x0.y)*255.0);
  c1+=dot(a,unpackUnorm4x8(x1.x)*255.0)+dot(b,unpackUnorm4x8(x1.y)*255.0);
#if RPT==4
  c2+=dot(a,unpackUnorm4x8(x2.x)*255.0)+dot(b,unpackUnorm4x8(x2.y)*255.0);
  c3+=dot(a,unpackUnorm4x8(x3.x)*255.0)+dot(b,unpackUnorm4x8(x3.y)*255.0);
#endif
#else
  uint wi=i>>1u;
  vec4 ev=vec4(a.xz,b.xz), od=vec4(a.yw,b.yw);
  uvec4 z0=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
  uvec4 z1=uvec4(w[w1+wi],w[w1+wi+1u],w[w1+wi+2u],w[w1+wi+3u]);
#if RPT==4
  uvec4 z2=uvec4(w[w2+wi],w[w2+wi+1u],w[w2+wi+2u],w[w2+wi+3u]);
  uvec4 z3=uvec4(w[w3+wi],w[w3+wi+1u],w[w3+wi+2u],w[w3+wi+3u]);
#endif
  c0+=dot(ev,uintBitsToFloat(z0<<16u))+dot(od,uintBitsToFloat(z0&0xffff0000u));
  c1+=dot(ev,uintBitsToFloat(z1<<16u))+dot(od,uintBitsToFloat(z1&0xffff0000u));
#if RPT==4
  c2+=dot(ev,uintBitsToFloat(z2<<16u))+dot(od,uintBitsToFloat(z2&0xffff0000u));
  c3+=dot(ev,uintBitsToFloat(z3<<16u))+dot(od,uintBitsToFloat(z3&0xffff0000u));
#endif
#endif
 }

#if BITS==4 && ROW_SCALE==1
 float subx=8.0*sumx;
 c0-=subx; c1-=subx;
#if RPT==4
 c2-=subx; c3-=subx;
#endif
#elif BITS==8
 float subx=128.0*sumx;
 c0-=subx; c1-=subx;
#if RPT==4
 c2-=subx; c3-=subx;
#endif
#endif

 c0=reduceLanes(c0); c1=reduceLanes(c1);
#if RPT==4
 c2=reduceLanes(c2); c3=reduceLanes(c3);
#endif
 if(lane==0u){
#if BITS==8 || (BITS==4 && ROW_SCALE==1)
  c0*=wf(p[1]+r0); c1*=wf(p[1]+r1);
#if RPT==4
  c2*=wf(p[1]+r2); c3*=wf(p[1]+r3);
#endif
#endif
  s[dst+r0]=c0;
  if(r0+1u<rows) s[dst+r0+1u]=c1;
#if RPT==4
  if(r0+2u<rows) s[dst+r0+2u]=c2;
  if(r0+3u<rows) s[dst+r0+3u]=c3;
#endif
 }
}
