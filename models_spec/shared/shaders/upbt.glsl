// 16-pair (32-row) x 8-token conflict-free LDS-tiled fused gate+up+activation prefill kernel.
// LOCAL_SIZE=256 (4 waves: waves 0-1 = tokens 0..3, waves 2-3 = tokens 4..7), BK=128 (4 KiB LDS).
// Each thread computes 1 row-pair (g, u) x 4 tokens = 8 accumulators -> <= 52 VGPRs (5 waves/SIMD)!
float tanh_gelu(float v){return tanh(clamp(.7978845608*v*(1.+.044715*v*v),-10.,10.));}
shared vec4 sx[16][16];

void main(){
 uint th=lid>>7u, sub=lid&127u;
 uint rpLoc=sub>>3u, kl=sub&7u;
 uint j0=th*4u;
 uint width=p[2], rows=p[5];
 uint rp=gl_WorkGroupID.x*16u+rpLoc;
 bool alive=(rp<rows);
 uint rrp=alive?rp:(rows-1u);
 uint sspan=rspan(p[3]), sbase0=t[8]+p[3]*8u;
 uint lj=lid>>5u, lk=lid&31u;
 uint g=2u*rrp, u=g+1u;
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
 uint wg=p[0]+g*wstride, wu=p[0]+u*wstride;
#if BITS==4
 uint scstride=width>>6u;
 uint sg=p[1]+g*scstride, su=p[1]+u*scstride;
#endif
 vec4 ag=vec4(0.0), au=vec4(0.0);

 for(uint base=0u;base<width;base+=128u){
  uint off=base+lk*4u;
  if(off<width) sx[(lj<<1u)|(lk&1u)][lk>>1u]=read4(sbase0+lj*sspan+off);
  barrier();
  uint i0=base+kl*8u;
  bool has2=(base+64u<width);
#if BITS==4
  uint wi0=i0>>3u, si0=base>>6u;
  uint xg0=w[wg+wi0], xu0=w[wu+wi0];
  float scg0=wf(sg+si0), scu0=wf(su+si0);
  uint xg1=has2?w[wg+wi0+8u]:0u, xu1=has2?w[wu+wi0+8u]:0u;
  float scg1=has2?wf(sg+si0+1u):0.0, scu1=has2?wf(su+si0+1u):0.0;
  {
   vec4 gl=(unpackUnorm4x8(xg0&0x0f0f0f0fu)*255.0-8.0)*scg0;
   vec4 gh=(unpackUnorm4x8((xg0>>4u)&0x0f0f0f0fu)*255.0-8.0)*scg0;
   vec4 ul=(unpackUnorm4x8(xu0&0x0f0f0f0fu)*255.0-8.0)*scu0;
   vec4 uh=(unpackUnorm4x8((xu0>>4u)&0x0f0f0f0fu)*255.0-8.0)*scu0;
   vec4 a=sx[(j0+0u)<<1u][kl], b=sx[((j0+0u)<<1u)|1u][kl]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][kl]; b=sx[((j0+1u)<<1u)|1u][kl]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][kl]; b=sx[((j0+2u)<<1u)|1u][kl]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][kl]; b=sx[((j0+3u)<<1u)|1u][kl]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
  if(has2){
   vec4 gl=(unpackUnorm4x8(xg1&0x0f0f0f0fu)*255.0-8.0)*scg1;
   vec4 gh=(unpackUnorm4x8((xg1>>4u)&0x0f0f0f0fu)*255.0-8.0)*scg1;
   vec4 ul=(unpackUnorm4x8(xu1&0x0f0f0f0fu)*255.0-8.0)*scu1;
   vec4 uh=(unpackUnorm4x8((xu1>>4u)&0x0f0f0f0fu)*255.0-8.0)*scu1;
   uint k2=8u+kl;
   vec4 a=sx[(j0+0u)<<1u][k2], b=sx[((j0+0u)<<1u)|1u][k2]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][k2]; b=sx[((j0+1u)<<1u)|1u][k2]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][k2]; b=sx[((j0+2u)<<1u)|1u][k2]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][k2]; b=sx[((j0+3u)<<1u)|1u][k2]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
#elif BITS==8
  uint wi0=i0>>2u;
  uvec2 xg0=uvec2(w[wg+wi0],w[wg+wi0+1u]), xu0=uvec2(w[wu+wi0],w[wu+wi0+1u]);
  uvec2 xg1=has2?uvec2(w[wg+wi0+16u],w[wg+wi0+17u]):uvec2(0u);
  uvec2 xu1=has2?uvec2(w[wu+wi0+16u],w[wu+wi0+17u]):uvec2(0u);
  {
   vec4 gl=unpackUnorm4x8(xg0.x)*255.0-128.0, gh=unpackUnorm4x8(xg0.y)*255.0-128.0;
   vec4 ul=unpackUnorm4x8(xu0.x)*255.0-128.0, uh=unpackUnorm4x8(xu0.y)*255.0-128.0;
   vec4 a=sx[(j0+0u)<<1u][kl], b=sx[((j0+0u)<<1u)|1u][kl]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][kl]; b=sx[((j0+1u)<<1u)|1u][kl]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][kl]; b=sx[((j0+2u)<<1u)|1u][kl]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][kl]; b=sx[((j0+3u)<<1u)|1u][kl]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
  if(has2){
   vec4 gl=unpackUnorm4x8(xg1.x)*255.0-128.0, gh=unpackUnorm4x8(xg1.y)*255.0-128.0;
   vec4 ul=unpackUnorm4x8(xu1.x)*255.0-128.0, uh=unpackUnorm4x8(xu1.y)*255.0-128.0;
   uint k2=8u+kl;
   vec4 a=sx[(j0+0u)<<1u][k2], b=sx[((j0+0u)<<1u)|1u][k2]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][k2]; b=sx[((j0+1u)<<1u)|1u][k2]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][k2]; b=sx[((j0+2u)<<1u)|1u][k2]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][k2]; b=sx[((j0+3u)<<1u)|1u][k2]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
#else
  uint wi0=i0>>1u;
  uvec4 zg0=uvec4(w[wg+wi0],w[wg+wi0+1u],w[wg+wi0+2u],w[wg+wi0+3u]);
  uvec4 zu0=uvec4(w[wu+wi0],w[wu+wi0+1u],w[wu+wi0+2u],w[wu+wi0+3u]);
  {
   vec4 gl=uintBitsToFloat(uvec4(zg0.x<<16u,zg0.x&0xffff0000u,zg0.y<<16u,zg0.y&0xffff0000u));
   vec4 gh=uintBitsToFloat(uvec4(zg0.z<<16u,zg0.z&0xffff0000u,zg0.w<<16u,zg0.w&0xffff0000u));
   vec4 ul=uintBitsToFloat(uvec4(zu0.x<<16u,zu0.x&0xffff0000u,zu0.y<<16u,zu0.y&0xffff0000u));
   vec4 uh=uintBitsToFloat(uvec4(zu0.z<<16u,zu0.z&0xffff0000u,zu0.w<<16u,zu0.w&0xffff0000u));
   vec4 a=sx[(j0+0u)<<1u][kl], b=sx[((j0+0u)<<1u)|1u][kl]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][kl]; b=sx[((j0+1u)<<1u)|1u][kl]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][kl]; b=sx[((j0+2u)<<1u)|1u][kl]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][kl]; b=sx[((j0+3u)<<1u)|1u][kl]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
  if(has2){
   uvec4 zg1=uvec4(w[wg+wi0+32u],w[wg+wi0+33u],w[wg+wi0+34u],w[wg+wi0+35u]);
   uvec4 zu1=uvec4(w[wu+wi0+32u],w[wu+wi0+33u],w[wu+wi0+34u],w[wu+wi0+35u]);
   vec4 gl=uintBitsToFloat(uvec4(zg1.x<<16u,zg1.x&0xffff0000u,zg1.y<<16u,zg1.y&0xffff0000u));
   vec4 gh=uintBitsToFloat(uvec4(zg1.z<<16u,zg1.z&0xffff0000u,zg1.w<<16u,zg1.w&0xffff0000u));
   vec4 ul=uintBitsToFloat(uvec4(zu1.x<<16u,zu1.x&0xffff0000u,zu1.y<<16u,zu1.y&0xffff0000u));
   vec4 uh=uintBitsToFloat(uvec4(zu1.z<<16u,zu1.z&0xffff0000u,zu1.w<<16u,zu1.w&0xffff0000u));
   uint k2=8u+kl;
   vec4 a=sx[(j0+0u)<<1u][k2], b=sx[((j0+0u)<<1u)|1u][k2]; ag.x+=dot(a,gl)+dot(b,gh); au.x+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+1u)<<1u][k2]; b=sx[((j0+1u)<<1u)|1u][k2]; ag.y+=dot(a,gl)+dot(b,gh); au.y+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+2u)<<1u][k2]; b=sx[((j0+2u)<<1u)|1u][k2]; ag.z+=dot(a,gl)+dot(b,gh); au.z+=dot(a,ul)+dot(b,uh);
   a=sx[(j0+3u)<<1u][k2]; b=sx[((j0+3u)<<1u)|1u][k2]; ag.w+=dot(a,gl)+dot(b,gh); au.w+=dot(a,ul)+dot(b,uh);
  }
#endif
  barrier();
 }
 ag+=subgroupShuffleXor(ag,4u); ag+=subgroupShuffleXor(ag,2u); ag+=subgroupShuffleXor(ag,1u);
 au+=subgroupShuffleXor(au,4u); au+=subgroupShuffleXor(au,2u); au+=subgroupShuffleXor(au,1u);
 if(alive && kl==0u){
#if BITS==8
  ag*=wf(p[1]+g); au*=wf(p[1]+u);
#endif
  uint dspan=rspan(p[4]), dbase=t[8]+p[4]*8u+j0*dspan+rp;
  vec4 gate=(p[6]==1u)?(ag/(1.0+exp(-ag))):(0.5*ag*vec4(1.0+tanh_gelu(ag.x),1.0+tanh_gelu(ag.y),1.0+tanh_gelu(ag.z),1.0+tanh_gelu(ag.w)));
  vec4 res=gate*au;
  s[dbase]=res.x; s[dbase+dspan]=res.y; s[dbase+2u*dspan]=res.z; s[dbase+3u*dspan]=res.w;
 }
}
