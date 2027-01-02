// High-occupancy batched routed-expert down+mix (LANES=16, RPT=2 -> 8 rows/wave, tok=gy).
float reduce16(float v){
 v+=subgroupShuffleXor(v,8u); v+=subgroupShuffleXor(v,4u);
 v+=subgroupShuffleXor(v,2u); v+=subgroupShuffleXor(v,1u);
 return v;
}
void main(){
 uint lane=lid&15u, sub=lid>>4u;
 uint rows=p[5], width=p[2];
 uint r0=(gx*4u+sub)*2u;
 if(r0>=rows) return;
 uint r1=min(r0+1u,rows-1u);
 uint ch=roff(CHOICE,gy), srcBase=roff(p[3],gy);
 uint wstride=width>>(BITS==4?3u:(BITS==8?2u:1u));
#if BITS==4
 uint scstride=width>>6u;
#endif
 float acc0=0.0, acc1=0.0;
 for(uint slot=0u;slot<p[8];slot++){
  uint expert=uint(s[ch+slot]);
  if(expert<p[6]||expert>=p[6]+p[7]) continue;
  uint wr0=(expert-p[6])*rows+r0, wr1=(expert-p[6])*rows+r1;
  uint w0=p[0]+wr0*wstride, w1=p[0]+wr1*wstride;
#if BITS==4
  uint s0=p[1]+wr0*scstride, s1=p[1]+wr1*scstride;
#endif
  uint src=srcBase+slot*width;
  float sum0=0.0, sum1=0.0;
#if BITS==8
  float sumx=0.0;
#endif
  for(uint i=lane*8u;i<width;i+=128u){
   vec4 a=read4(src+i), b=read4(src+i+4u);
#if BITS==4
   uint wi=i>>3u, si=i>>6u;
   uint x0=w[w0+wi], x1=w[w1+wi];
   float sc0=wf(s0+si), sc1=wf(s1+si);
   float sab=-8.0*((a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w));
   sum0+=(dot(a,unpackUnorm4x8(x0&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x0>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc0;
   sum1+=(dot(a,unpackUnorm4x8(x1&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x1>>4u)&0x0f0f0f0fu)*255.0)+sab)*sc1;
#elif BITS==8
   uint wi=i>>2u;
   sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
   uvec2 x0=uvec2(w[w0+wi],w[w0+wi+1u]), x1=uvec2(w[w1+wi],w[w1+wi+1u]);
   sum0+=dot(a,unpackUnorm4x8(x0.x)*255.0)+dot(b,unpackUnorm4x8(x0.y)*255.0);
   sum1+=dot(a,unpackUnorm4x8(x1.x)*255.0)+dot(b,unpackUnorm4x8(x1.y)*255.0);
#else
   uint wi=i>>1u;
   vec4 ev=vec4(a.xz,b.xz), od=vec4(a.yw,b.yw);
   uvec4 z0=uvec4(w[w0+wi],w[w0+wi+1u],w[w0+wi+2u],w[w0+wi+3u]);
   uvec4 z1=uvec4(w[w1+wi],w[w1+wi+1u],w[w1+wi+2u],w[w1+wi+3u]);
   sum0+=dot(ev,uintBitsToFloat(z0<<16u))+dot(od,uintBitsToFloat(z0&0xffff0000u));
   sum1+=dot(ev,uintBitsToFloat(z1<<16u))+dot(od,uintBitsToFloat(z1&0xffff0000u));
#endif
  }
#if BITS==8
  float subx=128.0*sumx;
  sum0=(sum0-subx)*wf(p[1]+wr0);
  sum1=(sum1-subx)*wf(p[1]+wr1);
#endif
  float wt=s[ch+16u+slot];
  acc0+=wt*sum0; acc1+=wt*sum1;
 }
 acc0=reduce16(acc0); acc1=reduce16(acc1);
 if(lane==0u){
  uint dbase=roff(p[4],gy);
  s[dbase+r0]+=acc0;
  if(r0+1u<rows) s[dbase+r0+1u]+=acc1;
 }
}
