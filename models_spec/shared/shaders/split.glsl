#ifndef WIDTH
#define WIDTH p[2]
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
// Fused multi-destination projection (q/k/v or qkv/z/a/b).
#ifdef BATCH
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 if(row>=p[13]) return;
 uint src=p[3];
#ifdef FIXED_WIDTH
 const uint width=WIDTH;
#else
 uint width=WIDTH;
#endif
 uint start=p[0]+row*(width*BITS/32u);
 float acc[8];
 for(uint j=0;j<8u;j++)acc[j]=0.;
 #ifdef PARTIAL
 const uint STEPS=(p[2]+ELEMS*LANES-1u)/(ELEMS*LANES);
#else
 const uint STEPS=(width+ELEMS*LANES-1u)/(ELEMS*LANES);
#endif
 for(uint step=0;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
  if(i>=width) continue;
#endif
#if ELEMS==4
#if BITS==4
  uint x=w[start+i/8u]>>(i&4u);
  vec4 wv=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
  float sc=wf(p[1]+row*(width/64u)+i/64u);
  for(uint j=0;j<8u;j++)acc[j]+=dot(read4(roff(src,j)+i),wv)*sc;
#elif BITS==8
  vec4 wv=unpackUnorm4x8(w[start+i/4u])*255.-128.;
  for(uint j=0;j<8u;j++)acc[j]+=dot(read4(roff(src,j)+i),wv);
#else
  uint k=start+i/2u;
  uvec2 z=uvec2(w[k],w[k+1u]);
  vec4 wv=uintBitsToFloat(uvec4(z.x<<16,z.x&0xffff0000u,z.y<<16,z.y&0xffff0000u));
  for(uint j=0;j<8u;j++)acc[j]+=dot(read4(roff(src,j)+i),wv);
#endif
#else
#if BITS==4
  uint x=w[start+i/8u];
  vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
  vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
  float sc=wf(p[1]+row*(width/64u)+i/64u);
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);acc[j]+=(dot(a,lo)+dot(b,hi))*sc;}
#elif BITS==8
  vec4 lo=unpackUnorm4x8(w[start+i/4u])*255.-128.;
  vec4 hi=unpackUnorm4x8(w[start+i/4u+1u])*255.-128.;
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);acc[j]+=dot(a,lo)+dot(b,hi);}
#else
  uint k=start+i/2u;
  uvec4 z=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
  vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);acc[j]+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);}
#endif
#endif
 }
 for(uint j=0;j<8u;j++)for(uint r=LANES/2u;r>0u;r>>=1u)acc[j]+=subgroupShuffleXor(acc[j],r);
#if BITS==8
 float sc=wf(p[1]+row);
 for(uint j=0;j<8u;j++)acc[j]*=sc;
#endif
 if(lane==0u){
  uint gr=p[4]+row,l0=p[5],l1=p[6],l2=p[7],base,off;
  if(gr<l0){base=p[9];off=gr;}
  else if(gr<l0+l1){base=p[10];off=gr-l0;}
  else if(gr<l0+l1+l2){base=p[11];off=gr-l0-l1;}
  else {base=p[12];off=gr-l0-l1-l2;}
  for(uint j=0;j<8u;j++)s[roff(base,j)+off]=acc[j];
 }
}
#else
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 if(row>=p[13]) return;
 uint src=p[3];
#ifdef FIXED_WIDTH
 const uint width=WIDTH;
#else
 uint width=WIDTH;
#endif
 uint start=p[0]+row*(width*BITS/32u);
 float sum=0.;
 #ifdef PARTIAL
 const uint STEPS=(p[2]+ELEMS*LANES-1u)/(ELEMS*LANES);
#else
 const uint STEPS=(width+ELEMS*LANES-1u)/(ELEMS*LANES);
#endif
 for(uint step=0;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
  if(i>=width) continue;
#endif
#if ELEMS==4
  vec4 a=read4(src+i);
#if BITS==4
  uint x=w[start+i/8u]>>(i&4u);
  vec4 wv=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
  sum+=dot(a,wv)*wf(p[1]+row*(width/64u)+i/64u);
#elif BITS==8
  sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.);
#else
  uint k=start+i/2u;
  uvec2 z=uvec2(w[k],w[k+1u]);
  vec4 wv=uintBitsToFloat(uvec4(z.x<<16,z.x&0xffff0000u,z.y<<16,z.y&0xffff0000u));
  sum+=dot(a,wv);
#endif
#else
  vec4 a=read4(src+i),b=read4(src+i+4u);
#if BITS==4
  uint x=w[start+i/8u];
  vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
  vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
  sum+=(dot(a,lo)+dot(b,hi))*wf(p[1]+row*(width/64u)+i/64u);
#elif BITS==8
  sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[start+i/4u+1u])*255.-128.);
#else
  uint k=start+i/2u;
  uvec4 z=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
  vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
  sum+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);
#endif
#endif
 }
 for(uint r=LANES/2u;r>0u;r>>=1u) sum+=subgroupShuffleXor(sum,r);
#if BITS==8
 sum*=wf(p[1]+row);
#endif
 if(lane==0u){
  uint gr=p[4]+row,l0=p[5],l1=p[6],l2=p[7],dst;
  if(gr<l0) dst=p[9]+gr;
  else if(gr<l0+l1) dst=p[10]+gr-l0;
  else if(gr<l0+l1+l2) dst=p[11]+gr-l0-l1;
  else dst=p[12]+gr-l0-l1-l2;
  s[dst]=sum;
 }
}
#endif
