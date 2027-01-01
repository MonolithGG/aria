#ifndef WIDTH
#define WIDTH p[1]
#endif
void main(){
 uint d=WIDTH,src=roff(p[2],gy),dst=roff(p[3],gy);
 if(p[5]==2u){
#ifdef FIXED
  const int CH=((WIDTH/4+63)/64);
  vec4 h[CH]; float ss=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){vec4 v=read4(src+j);h[k]=v;ss+=dot(v,v);}}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  float ss2=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   vec4 hv=h[k]*inv*wt+read4(dst+j);
   h[k]=hv; put4(dst+j,hv); ss2+=dot(hv,hv);
  }}
  float inv2=inversesqrt(subgroupAdd(ss2)/float(d)+1e-6);
  uint nw=p[0]+p[6],dstOut=roff(p[7],gy);
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 wt=vec4(wf(nw+j),wf(nw+j+1u),wf(nw+j+2u),wf(nw+j+3u));
   put4(dstOut+j,h[k]*inv2*wt);
  }}
  return;
#else
  float ss=0.;
  for(uint j=lid*4u;j<d;j+=256u){vec4 v=read4(src+j);ss+=dot(v,v);}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  float ss2=0.;
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   vec4 h=read4(src+j)*inv*wt+read4(dst+j);
   put4(dst+j,h); ss2+=dot(h,h);
  }
  float inv2=inversesqrt(subgroupAdd(ss2)/float(d)+1e-6);
  uint nw=p[0]+p[6],dstOut=roff(p[7],gy);
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 h=read4(dst+j);
   vec4 wt=vec4(wf(nw+j),wf(nw+j+1u),wf(nw+j+2u),wf(nw+j+3u));
   put4(dstOut+j,h*inv2*wt);
  }
  return;
#endif
 }
 if(p[5]==1u){
#ifdef FIXED
  const int CH=((WIDTH/4+63)/64);
  vec4 h[CH]; float ss=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){vec4 v=read4(src+j)+read4(dst+j);h[k]=v;ss+=dot(v,v);}}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  uint dstOut=roff(p[6],gy);
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 v=h[k]; put4(dst+j,v);
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   put4(dstOut+j,v*inv*wt);
  }}
  return;
#else
  uint dstOut=roff(p[6],gy);
  float ss=0.;
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 v=read4(src+j)+read4(dst+j);
   put4(dst+j,v); ss+=dot(v,v);
  }
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 v=read4(dst+j);
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   put4(dstOut+j,v*inv*wt);
  }
  return;
#endif
 }
 float ss=0;
 for(uint j=lid*4u;j<d;j+=256u){vec4 v=read4(src+j);ss+=dot(v,v);}
 float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
 for(uint j=lid*4u;j<d;j+=256u){
  vec4 v=read4(src+j);
  vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
  vec4 h=v*inv*wt;
  if(p[4]!=0u) put4(dst+j,h+read4(dst+j));
  else put4(dst+j,h);
 }
}
