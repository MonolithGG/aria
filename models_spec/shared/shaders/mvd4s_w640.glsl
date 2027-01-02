// Gemma3 w640 Q4 row-scale decode (LANES=16, RPT=1 -> 4 rows/wave, 5 steps, ~44 VGPRs -> 5-6 waves/SIMD!).
// Zero ELEMS=4 duplicate reads, zero -8.0 bloat, all 5 words prefetched cleanly in 1 burst!
void main(){
 uint lane=lid&15u, sub=lid>>4u;
 uint rows=p[6], src=p[3], dst=p[4];
 uint row=group*4u+sub;
 if(row>=rows) return;
 uint w0=p[0]+row*80u+lane;
 uint s0=src+lane*8u;
 float c=0.0, sumx=0.0;
 for(uint step=0u;step<5u;step++){
  uint off=step*128u;
  uint x=w[w0+step*16u];
  vec4 a=read4(s0+off), b=read4(s0+off+4u);
  sumx+=(a.x+a.y)+(a.z+a.w)+(b.x+b.y)+(b.z+b.w);
  c+=dot(a,unpackUnorm4x8(x&0x0f0f0f0fu)*255.0)+dot(b,unpackUnorm4x8((x>>4u)&0x0f0f0f0fu)*255.0);
 }
 c-=8.0*sumx;
 c+=subgroupShuffleXor(c,8u); c+=subgroupShuffleXor(c,4u);
 c+=subgroupShuffleXor(c,2u); c+=subgroupShuffleXor(c,1u);
 if(lane==0u) s[dst+row]=c*wf(p[1]+row);
}
