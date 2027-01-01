#ifndef WIDTH
#define WIDTH 1408
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
// Fused routed-expert down projection + weighted mix into the shared-expert output in T.
// Params: off, scale_off, width, src(F), dst(T), rows, first_expert, expert_count, top, ...
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 if(row>=p[5]) return;
 float acc=0.;
 const uint STEPS=(WIDTH+ELEMS*LANES-1u)/(ELEMS*LANES);
 for(uint slot=0;slot<p[8];slot++){
  uint expert=uint(s[CHOICE+slot]);
  if(expert<p[6]||expert>=p[6]+p[7]) continue;
  uint wr=(expert-p[6])*p[5]+row;
  uint start=p[0]+wr*(WIDTH*BITS/32u);
  uint src=p[3]+slot*p[2];
  float sum=0.;
  for(uint step=0;step<STEPS;step++){
   uint i=(lane+step*LANES)*ELEMS;
#if !defined(FIXED_WIDTH) || defined(BOUNDS)
   if(i>=WIDTH) continue;
#endif
   vec4 a=read4(src+i),b=read4(src+i+4u);
#if BITS==4
   uint x=w[start+i/8u];
   vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
   vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
   sum+=(dot(a,lo)+dot(b,hi))*wf(p[1]+wr*(WIDTH/64u)+i/64u);
#elif BITS==8
   sum+=dot(a,unpackUnorm4x8(w[start+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[start+i/4u+1u])*255.-128.);
#else
   uint k=start+i/2u;
   uvec4 z=uvec4(w[k],w[k+1u],w[k+2u],w[k+3u]);
   vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
   sum+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);
#endif
  }
#if BITS==8
  sum*=wf(p[1]+wr);
#endif
  acc+=s[CHOICE+16u+slot]*sum;
 }
 for(uint r=LANES/2u;r>0u;r>>=1u) acc+=subgroupShuffleXor(acc,r);
 if(lane==0u) s[p[4]+row]+=acc;
}
