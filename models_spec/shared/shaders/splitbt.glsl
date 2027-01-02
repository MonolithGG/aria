// Conflict-free LDS-tiled prefill-8 multi-destination projection:
// - BITS==4/8: LOCAL_SIZE=256 (32 rows x 8 tokens, RM=1), BK=128 (4 KiB LDS), prefetched x0+x1
// - BITS==16:  LOCAL_SIZE=128 (16 rows x 8 tokens, RM=2 x RN=4), BK=64 (2 KiB LDS)
#if BITS==16
shared vec4 sx[16][8];

void writeSplit4(uint row, uint j0, vec4 val){
 uint gr=p[4]+row, l0=p[5], l1=p[6], l2=p[7], base, off;
 if(gr<l0){base=p[9]; off=gr;}
 else if(gr<l0+l1){base=p[10]; off=gr-l0;}
 else if(gr<l0+l1+l2){base=p[11]; off=gr-l0-l1;}
 else {base=p[12]; off=gr-l0-l1-l2;}
 uint dspan=rspan(base), dbase=t[8]+base*8u+j0*dspan+off;
 s[dbase]=val.x; s[dbase+dspan]=val.y; s[dbase+2u*dspan]=val.z; s[dbase+3u*dspan]=val.w;
}

void main(){
 uint th=lid>>6u, sub=lid&63u;
 uint rq=sub>>3u, kl=sub&7u;
 uint j0=th*4u;
 uint width=p[2], rows=p[13];
 uint r0=gl_WorkGroupID.x*16u+rq*2u;
 uint rr0=min(r0,rows-1u), r1=min(r0+1u,rows-1u);
 uint sspan=rspan(p[3]), sbase0=t[8]+p[3]*8u;
 uint lj=lid>>4u, lk=lid&15u;
 uint wstride=width>>1u;
 uint w0=p[0]+rr0*wstride, w1=p[0]+r1*wstride;
 vec4 c0=vec4(0.0), c1=vec4(0.0);

 for(uint base=0u;base<width;base+=64u){
  sx[(lj<<1u)|(lk&1u)][lk>>1u]=read4(sbase0+lj*sspan+base+lk*4u);
  barrier();
  uint wi=(base+kl*8u)>>1u;
  uvec4 z0=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
  uvec4 z1=uvec4(w[w1+wi],w[w1+wi+1u],w[w1+wi+2u],w[w1+wi+3u]);
  {
   vec4 v0=uintBitsToFloat(uvec4(z0.x<<16u,z0.x&0xffff0000u,z0.y<<16u,z0.y&0xffff0000u));
   vec4 v1=uintBitsToFloat(uvec4(z1.x<<16u,z1.x&0xffff0000u,z1.y<<16u,z1.y&0xffff0000u));
   vec4 a0=sx[(j0+0u)<<1u][kl]; c0.x+=dot(a0,v0); c1.x+=dot(a0,v1);
   vec4 a1=sx[(j0+1u)<<1u][kl]; c0.y+=dot(a1,v0); c1.y+=dot(a1,v1);
   vec4 a2=sx[(j0+2u)<<1u][kl]; c0.z+=dot(a2,v0); c1.z+=dot(a2,v1);
   vec4 a3=sx[(j0+3u)<<1u][kl]; c0.w+=dot(a3,v0); c1.w+=dot(a3,v1);
  }
  {
   vec4 v0=uintBitsToFloat(uvec4(z0.z<<16u,z0.z&0xffff0000u,z0.w<<16u,z0.w&0xffff0000u));
   vec4 v1=uintBitsToFloat(uvec4(z1.z<<16u,z1.z&0xffff0000u,z1.w<<16u,z1.w&0xffff0000u));
   vec4 a0=sx[((j0+0u)<<1u)|1u][kl]; c0.x+=dot(a0,v0); c1.x+=dot(a0,v1);
   vec4 a1=sx[((j0+1u)<<1u)|1u][kl]; c0.y+=dot(a1,v0); c1.y+=dot(a1,v1);
   vec4 a2=sx[((j0+2u)<<1u)|1u][kl]; c0.z+=dot(a2,v0); c1.z+=dot(a2,v1);
   vec4 a3=sx[((j0+3u)<<1u)|1u][kl]; c0.w+=dot(a3,v0); c1.w+=dot(a3,v1);
  }
  barrier();
 }
 c0+=subgroupShuffleXor(c0,4u); c0+=subgroupShuffleXor(c0,2u); c0+=subgroupShuffleXor(c0,1u);
 c1+=subgroupShuffleXor(c1,4u); c1+=subgroupShuffleXor(c1,2u); c1+=subgroupShuffleXor(c1,1u);
 if(kl==0u){
  if(r0<rows) writeSplit4(r0,j0,c0);
  if(r0+1u<rows) writeSplit4(r0+1u,j0,c1);
 }
}
#else
shared vec4 sx[16][16];

void main(){
 uint rloc=lid>>3u, kl=lid&7u;
 uint row=gl_WorkGroupID.x*32u+rloc;
 uint width=p[2], rows=p[13];
 bool alive=(row<rows);
 uint rr=alive?row:(rows-1u);
 uint sspan=rspan(p[3]), sbase0=t[8]+p[3]*8u;
 uint lj=lid>>5u, lk=lid&31u;
 uint wbase=p[0]+rr*(width>>(BITS==4?3u:2u));
#if BITS==4
 uint scbase=p[1]+rr*(width>>6u);
#endif
 vec4 acc0=vec4(0.0), acc1=vec4(0.0);

 for(uint base=0u;base<width;base+=128u){
  uint off=base+lk*4u;
  if(off<width) sx[(lj<<1u)|(lk&1u)][lk>>1u]=read4(sbase0+lj*sspan+off);
  barrier();
  uint i0=base+kl*8u;
  bool has2=(base+64u<width);
#if BITS==4
  uint x0=w[wbase+(i0>>3u)];
  float sc0=wf(scbase+(base>>6u));
  uint x1=has2?w[wbase+((i0+64u)>>3u)]:0u;
  float sc1=has2?wf(scbase+(base>>6u)+1u):0.0;
  {
   vec4 lo0=(unpackUnorm4x8(x0&0x0f0f0f0fu)*255.0-8.0)*sc0;
   vec4 hi0=(unpackUnorm4x8((x0>>4u)&0x0f0f0f0fu)*255.0-8.0)*sc0;
   acc0.x+=dot(sx[0u][kl],lo0)+dot(sx[1u][kl],hi0);
   acc0.y+=dot(sx[2u][kl],lo0)+dot(sx[3u][kl],hi0);
   acc0.z+=dot(sx[4u][kl],lo0)+dot(sx[5u][kl],hi0);
   acc0.w+=dot(sx[6u][kl],lo0)+dot(sx[7u][kl],hi0);
   acc1.x+=dot(sx[8u][kl],lo0)+dot(sx[9u][kl],hi0);
   acc1.y+=dot(sx[10u][kl],lo0)+dot(sx[11u][kl],hi0);
   acc1.z+=dot(sx[12u][kl],lo0)+dot(sx[13u][kl],hi0);
   acc1.w+=dot(sx[14u][kl],lo0)+dot(sx[15u][kl],hi0);
  }
  if(has2){
   vec4 lo1=(unpackUnorm4x8(x1&0x0f0f0f0fu)*255.0-8.0)*sc1;
   vec4 hi1=(unpackUnorm4x8((x1>>4u)&0x0f0f0f0fu)*255.0-8.0)*sc1;
   uint k2=8u+kl;
   acc0.x+=dot(sx[0u][k2],lo1)+dot(sx[1u][k2],hi1);
   acc0.y+=dot(sx[2u][k2],lo1)+dot(sx[3u][k2],hi1);
   acc0.z+=dot(sx[4u][k2],lo1)+dot(sx[5u][k2],hi1);
   acc0.w+=dot(sx[6u][k2],lo1)+dot(sx[7u][k2],hi1);
   acc1.x+=dot(sx[8u][k2],lo1)+dot(sx[9u][k2],hi1);
   acc1.y+=dot(sx[10u][k2],lo1)+dot(sx[11u][k2],hi1);
   acc1.z+=dot(sx[12u][k2],lo1)+dot(sx[13u][k2],hi1);
   acc1.w+=dot(sx[14u][k2],lo1)+dot(sx[15u][k2],hi1);
  }
#else
  uint wi0=i0>>2u;
  uvec2 x0=uvec2(w[wbase+wi0],w[wbase+wi0+1u]);
  uvec2 x1=has2?uvec2(w[wbase+wi0+16u],w[wbase+wi0+17u]):uvec2(0u);
  {
   vec4 lo0=unpackUnorm4x8(x0.x)*255.0-128.0;
   vec4 hi0=unpackUnorm4x8(x0.y)*255.0-128.0;
   acc0.x+=dot(sx[0u][kl],lo0)+dot(sx[1u][kl],hi0);
   acc0.y+=dot(sx[2u][kl],lo0)+dot(sx[3u][kl],hi0);
   acc0.z+=dot(sx[4u][kl],lo0)+dot(sx[5u][kl],hi0);
   acc0.w+=dot(sx[6u][kl],lo0)+dot(sx[7u][kl],hi0);
   acc1.x+=dot(sx[8u][kl],lo0)+dot(sx[9u][kl],hi0);
   acc1.y+=dot(sx[10u][kl],lo0)+dot(sx[11u][kl],hi0);
   acc1.z+=dot(sx[12u][kl],lo0)+dot(sx[13u][kl],hi0);
   acc1.w+=dot(sx[14u][kl],lo0)+dot(sx[15u][kl],hi0);
  }
  if(has2){
   vec4 lo1=unpackUnorm4x8(x1.x)*255.0-128.0;
   vec4 hi1=unpackUnorm4x8(x1.y)*255.0-128.0;
   uint k2=8u+kl;
   acc0.x+=dot(sx[0u][k2],lo1)+dot(sx[1u][k2],hi1);
   acc0.y+=dot(sx[2u][k2],lo1)+dot(sx[3u][k2],hi1);
   acc0.z+=dot(sx[4u][k2],lo1)+dot(sx[5u][k2],hi1);
   acc0.w+=dot(sx[6u][k2],lo1)+dot(sx[7u][k2],hi1);
   acc1.x+=dot(sx[8u][k2],lo1)+dot(sx[9u][k2],hi1);
   acc1.y+=dot(sx[10u][k2],lo1)+dot(sx[11u][k2],hi1);
   acc1.z+=dot(sx[12u][k2],lo1)+dot(sx[13u][k2],hi1);
   acc1.w+=dot(sx[14u][k2],lo1)+dot(sx[15u][k2],hi1);
  }
#endif
  barrier();
 }
 acc0+=subgroupShuffleXor(acc0,4u); acc0+=subgroupShuffleXor(acc0,2u); acc0+=subgroupShuffleXor(acc0,1u);
 acc1+=subgroupShuffleXor(acc1,4u); acc1+=subgroupShuffleXor(acc1,2u); acc1+=subgroupShuffleXor(acc1,1u);
 if(alive && kl==0u){
#if BITS==8
  float sc=wf(p[1]+rr);
  acc0*=sc; acc1*=sc;
#endif
  uint gr=p[4]+row, l0=p[5], l1=p[6], l2=p[7], base, off;
  if(gr<l0){base=p[9]; off=gr;}
  else if(gr<l0+l1){base=p[10]; off=gr-l0;}
  else if(gr<l0+l1+l2){base=p[11]; off=gr-l0-l1;}
  else {base=p[12]; off=gr-l0-l1-l2;}
  uint dspan=rspan(base), dbase=t[8]+base*8u+off;
  s[dbase]=acc0.x; s[dbase+dspan]=acc0.y; s[dbase+2u*dspan]=acc0.z; s[dbase+3u*dspan]=acc0.w;
  s[dbase+4u*dspan]=acc1.x; s[dbase+5u*dspan]=acc1.y; s[dbase+6u*dspan]=acc1.z; s[dbase+7u*dspan]=acc1.w;
 }
}
#endif
