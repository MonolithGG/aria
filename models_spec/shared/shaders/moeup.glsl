#ifndef WIDTH
#define WIDTH 1536
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
// Fused routed-expert gate+up projection with SiLU epilogue and expert selection.
// Params: off, scale_off, width, src, dst, rows_per_expert, first_expert, expert_count,
//         out_stride, act, top, ...
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 uint per=p[5];
 if(row>=per*p[10]) return;
 uint slot=row/per;
 uint outrow=row%per;
 uint expert=uint(s[CHOICE+slot]);
 if(expert<p[6]||expert>=p[6]+p[7]) return;
 uint dst=p[4]+slot*p[8]+outrow;
 uint wrow=(expert-p[6])*2u*per+2u*outrow;
 uint sg=p[0]+wrow*(WIDTH*BITS/32u),su=p[0]+(wrow+1u)*(WIDTH*BITS/32u);
 uint src=p[3];
 float ag=0.,au=0.;
 const uint STEPS=(WIDTH+ELEMS*LANES-1u)/(ELEMS*LANES);
 for(uint step=0;step<STEPS;step++){
  uint i=(lane+step*LANES)*ELEMS;
#if ELEMS==4
  vec4 a=read4(src+i);
#if BITS==4
  uint xg=w[sg+i/8u]>>(i&4u),xu=w[su+i/8u]>>(i&4u);
  ag+=dot(a,unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.)*wf(p[1]+wrow*(WIDTH/64u)+i/64u);
  au+=dot(a,unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.)*wf(p[1]+(wrow+1u)*(WIDTH/64u)+i/64u);
#elif BITS==8
  ag+=dot(a,unpackUnorm4x8(w[sg+i/4u])*255.-128.);
  au+=dot(a,unpackUnorm4x8(w[su+i/4u])*255.-128.);
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec2 zg=uvec2(w[kg],w[kg+1u]),zu=uvec2(w[ku],w[ku+1u]);
  ag+=dot(a,uintBitsToFloat(uvec4(zg.x<<16,zg.x&0xffff0000u,zg.y<<16,zg.y&0xffff0000u)));
  au+=dot(a,uintBitsToFloat(uvec4(zu.x<<16,zu.x&0xffff0000u,zu.y<<16,zu.y&0xffff0000u)));
#endif
#else
  vec4 a=read4(src+i),b=read4(src+i+4u);
#if BITS==4
  uint xg=w[sg+i/8u],xu=w[su+i/8u];
  vec4 gl=unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.;
  vec4 gh=unpackUnorm4x8((xg>>4)&0x0f0f0f0fu)*255.-8.;
  vec4 ul=unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.;
  vec4 uh=unpackUnorm4x8((xu>>4)&0x0f0f0f0fu)*255.-8.;
  ag+=(dot(a,gl)+dot(b,gh))*wf(p[1]+wrow*(WIDTH/64u)+i/64u);
  au+=(dot(a,ul)+dot(b,uh))*wf(p[1]+(wrow+1u)*(WIDTH/64u)+i/64u);
#elif BITS==8
  ag+=dot(a,unpackUnorm4x8(w[sg+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[sg+i/4u+1u])*255.-128.);
  au+=dot(a,unpackUnorm4x8(w[su+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[su+i/4u+1u])*255.-128.);
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec4 zg=uvec4(w[kg],w[kg+1u],w[kg+2u],w[kg+3u]);
  uvec4 zu=uvec4(w[ku],w[ku+1u],w[ku+2u],w[ku+3u]);
  ag+=dot(vec4(a.xz,b.xz),uintBitsToFloat(zg<<16))+dot(vec4(a.yw,b.yw),uintBitsToFloat(zg&0xffff0000u));
  au+=dot(vec4(a.xz,b.xz),uintBitsToFloat(zu<<16))+dot(vec4(a.yw,b.yw),uintBitsToFloat(zu&0xffff0000u));
#endif
#endif
 }
 for(uint r=LANES/2u;r>0u;r>>=1u){ag+=subgroupShuffleXor(ag,r);au+=subgroupShuffleXor(au,r);}
#if BITS==8
 ag*=wf(p[1]+wrow);
 au*=wf(p[1]+wrow+1u);
#endif
 if(lane==0u){
  float gate=p[9]==1u?ag*sig(ag):.5*ag*(1.+tanh(clamp(.7978845608*ag*(1.+.044715*ag*ag),-10.,10.)));
  s[dst]=gate*au;
 }
}
