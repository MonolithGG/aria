#ifndef WIDTH
#define WIDTH p[2]
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 uint src=p[3],dst=p[4]+row;
#ifdef FIXED_WIDTH
 const uint width=WIDTH;
#else
 uint width=WIDTH;
#endif
 if(p[5]!=0){
  uint j=row/p[5],expert=uint(s[CHOICE+j]);
  if(expert<p[6]||expert>=p[6]+p[7])return;
  src+=j*p[8]; dst=p[4]+j*p[9]+row%p[5];
  row=(expert-p[6])*p[5]+row%p[5];
 } else if(p[14]!=0u && row>=p[6]) return;
 uint start=p[0]+row*(width*BITS/32u);
 float sum=0;
 #ifdef PARTIAL
 const uint STEPS=(p[2]+ELEMS*LANES-1u)/(ELEMS*LANES);
#else
 const uint STEPS=(width+ELEMS*LANES-1u)/(ELEMS*LANES);
#endif
#if BITS==4
 if(p[13]!=0u){
  for(uint step=0;step<STEPS;step++){
   uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
   if(i>=width) continue;
#endif
#if ELEMS==4
   uint x=w[start+i/8u]>>(i&4u);
   sum+=dot(read4(src+i),unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.);
#elif ELEMS==8
   uint x=w[start+i/8u];
   vec4 a=read4(src+i),b=read4(src+i+4u);
   vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
   vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
   sum+=dot(a,lo)+dot(b,hi);
#else
   uint x0=w[start+i/8u],x1=w[start+i/8u+1u];
   vec4 a=read4(src+i),b=read4(src+i+4u),c=read4(src+i+8u),d=read4(src+i+12u);
   sum+=dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.-8.)+dot(b,unpackUnorm4x8((x0>>4)&0x0f0f0f0fu)*255.-8.)
       +dot(c,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.-8.)+dot(d,unpackUnorm4x8((x1>>4)&0x0f0f0f0fu)*255.-8.);
#endif
  }
 }else{
  for(uint step=0;step<STEPS;step++){
   uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
   if(i>=width) continue;
#endif
#if ELEMS==4
   uint x=w[start+i/8u]>>(i&4u);
   float sc=wf(p[1]+row*(width/64u)+i/64u);
   sum+=dot(read4(src+i),unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.)*sc;
#elif ELEMS==8
   uint x=w[start+i/8u];
   vec4 a=read4(src+i),b=read4(src+i+4u);
   vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
   vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
   float sc=wf(p[1]+row*(width/64u)+i/64u);
   sum+=(dot(a,lo)+dot(b,hi))*sc;
#else
   uint x0=w[start+i/8u],x1=w[start+i/8u+1u];
   vec4 a=read4(src+i),b=read4(src+i+4u),c=read4(src+i+8u),d=read4(src+i+12u);
   float sc=wf(p[1]+row*(width/64u)+i/64u);
   sum+=(dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.-8.)+dot(b,unpackUnorm4x8((x0>>4)&0x0f0f0f0fu)*255.-8.)
        +dot(c,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.-8.)+dot(d,unpackUnorm4x8((x1>>4)&0x0f0f0f0fu)*255.-8.))*sc;
#endif
  }
 }
#else
 for(uint step=0;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
  if(i>=width) continue;
#endif
#if ELEMS==4
  vec4 a=read4(src+i);
#if BITS==8
  sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.);
#else
  uint k=start+i/2u;
  uvec2 z=uvec2(w[k],w[k+1u]);
  vec4 wv=uintBitsToFloat(uvec4(z.x<<16,z.x&0xffff0000u,z.y<<16,z.y&0xffff0000u));
  sum+=dot(a,wv);
#endif
#elif ELEMS==8
  vec4 a=read4(src+i),b=read4(src+i+4u);
#if BITS==8
  sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[start+i/4u+1u])*255.-128.);
#else
  uint k=start+i/2u;
  uvec4 z=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
  vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
  sum+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);
#endif
#else
  vec4 a=read4(src+i),b=read4(src+i+4u),c=read4(src+i+8u),d=read4(src+i+12u);
#if BITS==8
  uint q=start+i/4u;
  sum+=dot(a,unpackUnorm4x8(w[q])*255.-128.)+dot(b,unpackUnorm4x8(w[q+1u])*255.-128.)
      +dot(c,unpackUnorm4x8(w[q+2u])*255.-128.)+dot(d,unpackUnorm4x8(w[q+3u])*255.-128.);
#else
  uint k=start+i/2u;
  uvec4 z0=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
  uvec4 z1=uvec4(w[k+4u],w[k+5u],w[k+6u],w[k+7u]);
  vec4 lo0=uintBitsToFloat(z0<<16),hi0=uintBitsToFloat(z0&0xffff0000u);
  vec4 lo1=uintBitsToFloat(z1<<16),hi1=uintBitsToFloat(z1&0xffff0000u);
  sum+=dot(vec4(a.xz,b.xz),lo0)+dot(vec4(a.yw,b.yw),hi0)+dot(vec4(c.xz,d.xz),lo1)+dot(vec4(c.yw,d.yw),hi1);
#endif
#endif
 }
#endif
 for(uint r=LANES/2u;r>0u;r>>=1u) sum+=subgroupShuffleXor(sum,r);
#if BITS==8
 sum*=wf(p[1]+row);
#elif BITS==4
 if(p[13]!=0u) sum*=wf(p[1]+row);
#endif
 if(lane==0u)s[dst]=sum;
}
