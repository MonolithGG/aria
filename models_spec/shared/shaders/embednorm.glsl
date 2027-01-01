#ifndef WIDTH
#define WIDTH p[2]
#endif
// Fused BF16 embedding lookup + first RMSNorm. One workgroup per position.
#ifdef BATCH
void main(){
#ifdef FIXED_WIDTH
 const uint d=WIDTH;
#else
 uint d=WIDTH;
#endif
 uint token=t[16u+POSB+gy];
 if(token<p[3]||token>=p[3]+p[4])return;
 uint base=(token-p[3])*d;
 float scale=uintBitsToFloat(p[5]);
 float ss=0.;
 const uint STEPS=(d+255u)/256u;
 for(uint step=0;step<STEPS;step++){
  uint i=(lid+step*64u)*4u;
  if(i>=d) continue;
  vec4 v=bf4(p[0],base+i)*scale;
  ss+=dot(v,v);
 }
 float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
 uint ho=roff(H,gy),no=roff(N,gy);
 const uint STEPS2=(d+255u)/256u;
 for(uint step=0;step<STEPS2;step++){
  uint i=(lid+step*64u)*4u;
  if(i>=d) continue;
  vec4 v=bf4(p[0],base+i)*scale;
  put4(ho+i,v);
  vec4 wt=vec4(wf(p[1]+i),wf(p[1]+i+1u),wf(p[1]+i+2u),wf(p[1]+i+3u));
  put4(no+i,v*inv*wt);
 }
}
#else
void main(){
#ifdef FIXED_WIDTH
 const uint d=WIDTH;
#else
 uint d=WIDTH;
#endif
 uint token=t[16u+pos];
 if(token<p[3]||token>=p[3]+p[4])return;
 uint base=(token-p[3])*d;
 float scale=uintBitsToFloat(p[5]);
 float ss=0.;
 const uint STEPS=(d+255u)/256u;
 for(uint step=0;step<STEPS;step++){
  uint i=(lid+step*64u)*4u;
  if(i>=d) continue;
  vec4 v=bf4(p[0],base+i)*scale;
  ss+=dot(v,v);
 }
 float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
 const uint STEPS2=(d+255u)/256u;
 for(uint step=0;step<STEPS2;step++){
  uint i=(lid+step*64u)*4u;
  if(i>=d) continue;
  vec4 v=bf4(p[0],base+i)*scale;
  put4(H+i,v);
  vec4 wt=vec4(wf(p[1]+i),wf(p[1]+i+1u),wf(p[1]+i+2u),wf(p[1]+i+3u));
  put4(N+i,v*inv*wt);
 }
}
#endif
