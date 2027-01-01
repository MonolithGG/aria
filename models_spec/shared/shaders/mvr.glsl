#ifndef WIDTH
#define WIDTH p[2]
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
#ifndef ROWS
#define ROWS 4
#endif
// Multi-row matrix-vector: cache the input vector in registers once per workgroup and
// reuse it across ROWS weight rows per lane subgroup.
void main(){
 uint lane=lid&(LANES-1u);
 uint sub=lid/LANES;
 uint per=(64u/LANES)*ROWS;
 uint base=group*per+sub*ROWS;
 if(base>=p[6]) return;
 const uint STEPS=(WIDTH+ELEMS*LANES-1u)/(ELEMS*LANES);
#if ELEMS==4
 const uint K=1u;
#elif ELEMS==8
 const uint K=2u;
#else
 const uint K=4u;
#endif
 vec4 xv[STEPS*K];
 for(uint step=0;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
  if(i>=WIDTH) continue;
#endif
  for(uint k=0u;k<K;k++) xv[step*K+k]=read4(p[3]+i+4u*k);
 }
 for(uint rr=0u;rr<ROWS;rr++){
  uint row=base+rr;
  if(row>=p[6]) break;
  uint start=p[0]+row*(WIDTH*BITS/32u);
  float sum=0.;
  for(uint step=0;step<STEPS;step++){
   uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
   if(i>=WIDTH) continue;
#endif
#if BITS==4
   if(p[13]!=0u){
#if ELEMS==8
    uint x=w[start+i/8u];
    vec4 a=xv[step*2u],b=xv[step*2u+1u];
    sum+=dot(a,unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.)+dot(b,unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.);
#endif
   }else{
#if ELEMS==8
    uint x=w[start+i/8u];
    vec4 a=xv[step*2u],b=xv[step*2u+1u];
    float sc=wf(p[1]+row*(WIDTH/64u)+i/64u);
    sum+=(dot(a,unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.)+dot(b,unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.))*sc;
#endif
   }
#elif BITS==8
#if ELEMS==8
   vec4 a=xv[step*2u],b=xv[step*2u+1u];
   sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[start+i/4u+1u])*255.-128.);
#endif
#else
#if ELEMS==8
   vec4 a=xv[step*2u],b=xv[step*2u+1u];
   uint k=start+i/2u;
   uvec4 z=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
   vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
   sum+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);
#endif
#endif
  }
  for(uint r=LANES/2u;r>0u;r>>=1u) sum+=subgroupShuffleXor(sum,r);
#if BITS==8
  if(lane==0u) sum*=wf(p[1]+row);
#elif BITS==4
  if(p[13]!=0u && lane==0u) sum*=wf(p[1]+row);
#endif
  if(lane==0u) s[p[4]+row]=sum;
 }
}
