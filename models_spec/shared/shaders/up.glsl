#ifndef WIDTH
#define WIDTH p[2]
#endif
#ifndef ELEMS
#define ELEMS 8
#endif
float tanh_gelu(float v){return tanh(clamp(.7978845608*v*(1.+.044715*v*v),-10.,10.));}
// Fused gate+up projection with activation epilogue. Row pairs are interleaved in the bank.
#ifdef BATCH
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 if(row>=p[5]) return;
 uint src=p[3];
#ifdef FIXED_WIDTH
 const uint width=WIDTH;
#else
 uint width=WIDTH;
#endif
 uint rg=2u*row,ru=rg+1u;
 uint sg=p[0]+rg*(width*BITS/32u),su=p[0]+ru*(width*BITS/32u);
 float ag[8],au[8];
 for(uint j=0;j<8u;j++){ag[j]=0.;au[j]=0.;}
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
  uint xg=w[sg+i/8u]>>(i&4u),xu=w[su+i/8u]>>(i&4u);
  vec4 gl=unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.;
  vec4 ul=unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.;
  uint ci=i/64u,cols=width/64u;
  float scg=wf(p[1]+rg*cols+ci),scu=wf(p[1]+ru*cols+ci);
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i);ag[j]+=dot(a,gl)*scg;au[j]+=dot(a,ul)*scu;}
#elif BITS==8
  vec4 gl=unpackUnorm4x8(w[sg+i/4u])*255.-128.;
  vec4 ul=unpackUnorm4x8(w[su+i/4u])*255.-128.;
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i);ag[j]+=dot(a,gl);au[j]+=dot(a,ul);}
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec2 zg=uvec2(w[kg],w[kg+1u]),zu=uvec2(w[ku],w[ku+1u]);
  vec4 gl=uintBitsToFloat(uvec4(zg.x<<16,zg.x&0xffff0000u,zg.y<<16,zg.y&0xffff0000u));
  vec4 ul=uintBitsToFloat(uvec4(zu.x<<16,zu.x&0xffff0000u,zu.y<<16,zu.y&0xffff0000u));
  for(uint j=0;j<8u;j++){vec4 a=read4(roff(src,j)+i);ag[j]+=dot(a,gl);au[j]+=dot(a,ul);}
#endif
#else
#if BITS==4
  uint xg=w[sg+i/8u],xu=w[su+i/8u];
  vec4 gl=unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.;
  vec4 gh=unpackUnorm4x8((xg>>4)&0x0f0f0f0fu)*255.-8.;
  vec4 ul=unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.;
  vec4 uh=unpackUnorm4x8((xu>>4)&0x0f0f0f0fu)*255.-8.;
  uint ci=i/64u,cols=width/64u;
  float scg=wf(p[1]+rg*cols+ci),scu=wf(p[1]+ru*cols+ci);
  for(uint j=0;j<8u;j++){
   vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);
   ag[j]+=(dot(a,gl)+dot(b,gh))*scg;
   au[j]+=(dot(a,ul)+dot(b,uh))*scu;
  }
#elif BITS==8
  vec4 gl=unpackUnorm4x8(w[sg+i/4u])*255.-128.;
  vec4 gh=unpackUnorm4x8(w[sg+i/4u+1u])*255.-128.;
  vec4 ul=unpackUnorm4x8(w[su+i/4u])*255.-128.;
  vec4 uh=unpackUnorm4x8(w[su+i/4u+1u])*255.-128.;
  for(uint j=0;j<8u;j++){
   vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);
   ag[j]+=dot(a,gl)+dot(b,gh);
   au[j]+=dot(a,ul)+dot(b,uh);
  }
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec4 zg=uvec4(w[kg],w[kg+1u],w[kg+2u],w[kg+3u]);
  uvec4 zu=uvec4(w[ku],w[ku+1u],w[ku+2u],w[ku+3u]);
  vec4 glo=uintBitsToFloat(zg<<16),ghi=uintBitsToFloat(zg&0xffff0000u);
  vec4 ulo=uintBitsToFloat(zu<<16),uhi=uintBitsToFloat(zu&0xffff0000u);
  for(uint j=0;j<8u;j++){
   vec4 a=read4(roff(src,j)+i),b=read4(roff(src,j)+i+4u);
   ag[j]+=dot(vec4(a.xz,b.xz),glo)+dot(vec4(a.yw,b.yw),ghi);
   au[j]+=dot(vec4(a.xz,b.xz),ulo)+dot(vec4(a.yw,b.yw),uhi);
  }
#endif
#endif
 }
 for(uint j=0;j<8u;j++){
  for(uint r=LANES/2u;r>0u;r>>=1u){ag[j]+=subgroupShuffleXor(ag[j],r);au[j]+=subgroupShuffleXor(au[j],r);}
 }
#if BITS==8
 float scg=wf(p[1]+rg),scu=wf(p[1]+ru);
 for(uint j=0;j<8u;j++){ag[j]*=scg;au[j]*=scu;}
#endif
 if(lane==0u)for(uint j=0;j<8u;j++){
  float gv=ag[j];
  float gate=p[6]==1u?gv*sig(gv):.5*gv*(1.+tanh_gelu(gv));
  s[roff(p[4],j)+row]=gate*au[j];
 }
}
#else
void main(){
 uint row=group*(64u/LANES)+(lid/LANES);
 uint lane=lid&(LANES-1u);
 if(row>=p[5]) return;
 uint src=p[3];
#ifdef FIXED_WIDTH
 const uint width=WIDTH;
#else
 uint width=WIDTH;
#endif
 uint rg=2u*row,ru=rg+1u;
 uint sg=p[0]+rg*(width*BITS/32u),su=p[0]+ru*(width*BITS/32u);
 float ag=0.,au=0.;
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
  uint xg=w[sg+i/8u]>>(i&4u),xu=w[su+i/8u]>>(i&4u);
  vec4 gl=unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.;
  vec4 ul=unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.;
  uint ci=i/64u,cols=width/64u;
  ag+=dot(a,gl)*wf(p[1]+rg*cols+ci);
  au+=dot(a,ul)*wf(p[1]+ru*cols+ci);
#elif BITS==8
  ag+=dot(a,unpackUnorm4x8(w[sg+i/4u])*255.-128.);
  au+=dot(a,unpackUnorm4x8(w[su+i/4u])*255.-128.);
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec2 zg=uvec2(w[kg],w[kg+1u]),zu=uvec2(w[ku],w[ku+1u]);
  vec4 gl=uintBitsToFloat(uvec4(zg.x<<16,zg.x&0xffff0000u,zg.y<<16,zg.y&0xffff0000u));
  vec4 ul=uintBitsToFloat(uvec4(zu.x<<16,zu.x&0xffff0000u,zu.y<<16,zu.y&0xffff0000u));
  ag+=dot(a,gl); au+=dot(a,ul);
#endif
#else
  vec4 a=read4(src+i),b=read4(src+i+4u);
#if BITS==4
  uint xg=w[sg+i/8u],xu=w[su+i/8u];
  vec4 gl=unpackUnorm4x8(xg&0x0f0f0f0fu)*255.-8.;
  vec4 gh=unpackUnorm4x8((xg>>4)&0x0f0f0f0fu)*255.-8.;
  vec4 ul=unpackUnorm4x8(xu&0x0f0f0f0fu)*255.-8.;
  vec4 uh=unpackUnorm4x8((xu>>4)&0x0f0f0f0fu)*255.-8.;
  uint ci=i/64u,cols=width/64u;
  ag+=(dot(a,gl)+dot(b,gh))*wf(p[1]+rg*cols+ci);
  au+=(dot(a,ul)+dot(b,uh))*wf(p[1]+ru*cols+ci);
#elif BITS==8
  ag+=dot(a,unpackUnorm4x8(w[sg+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[sg+i/4u+1u])*255.-128.);
  au+=dot(a,unpackUnorm4x8(w[su+i/4u])*255.-128.)+dot(b,unpackUnorm4x8(w[su+i/4u+1u])*255.-128.);
#else
  uint kg=sg+i/2u,ku=su+i/2u;
  uvec4 zg=uvec4(w[kg],w[kg+1u],w[kg+2u],w[kg+3u]);
  uvec4 zu=uvec4(w[ku],w[ku+1u],w[ku+2u],w[ku+3u]);
  vec4 glo=uintBitsToFloat(zg<<16),ghi=uintBitsToFloat(zg&0xffff0000u);
  vec4 ulo=uintBitsToFloat(zu<<16),uhi=uintBitsToFloat(zu&0xffff0000u);
  ag+=dot(vec4(a.xz,b.xz),glo)+dot(vec4(a.yw,b.yw),ghi);
  au+=dot(vec4(a.xz,b.xz),ulo)+dot(vec4(a.yw,b.yw),uhi);
#endif
#endif
 }
 for(uint r=LANES/2u;r>0u;r>>=1u){ag+=subgroupShuffleXor(ag,r);au+=subgroupShuffleXor(au,r);}
#if BITS==8
 ag*=wf(p[1]+rg); au*=wf(p[1]+ru);
#endif
 if(lane==0u){
  float gate=p[6]==1u?ag*sig(ag):.5*ag*(1.+tanh_gelu(ag));
  s[p[4]+row]=gate*au;
 }
}
#endif
