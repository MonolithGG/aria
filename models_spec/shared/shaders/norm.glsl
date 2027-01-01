#ifndef WIDTH
#define WIDTH p[1]
#endif
void main(){
#ifdef FIXED_WIDTH
 const uint d=WIDTH;
#else
 uint d=WIDTH;
#endif
 if(p[5]==2u){
#ifdef FIXED
#if WIDTH==640
  float t0=s[p[2]+lid],t1=s[p[2]+lid+64u],t2=s[p[2]+lid+128u],t3=s[p[2]+lid+192u],t4=s[p[2]+lid+256u];
  float t5=s[p[2]+lid+320u],t6=s[p[2]+lid+384u],t7=s[p[2]+lid+448u],t8=s[p[2]+lid+512u],t9=s[p[2]+lid+576u];
  float ss=t0*t0+t1*t1+t2*t2+t3*t3+t4*t4+t5*t5+t6*t6+t7*t7+t8*t8+t9*t9;
  float inv=inversesqrt(subgroupAdd(ss)/640.+1e-6);
  float h0=t0*inv*wf(p[0]+lid)+s[p[3]+lid];
  float h1=t1*inv*wf(p[0]+lid+64u)+s[p[3]+lid+64u];
  float h2=t2*inv*wf(p[0]+lid+128u)+s[p[3]+lid+128u];
  float h3=t3*inv*wf(p[0]+lid+192u)+s[p[3]+lid+192u];
  float h4=t4*inv*wf(p[0]+lid+256u)+s[p[3]+lid+256u];
  float h5=t5*inv*wf(p[0]+lid+320u)+s[p[3]+lid+320u];
  float h6=t6*inv*wf(p[0]+lid+384u)+s[p[3]+lid+384u];
  float h7=t7*inv*wf(p[0]+lid+448u)+s[p[3]+lid+448u];
  float h8=t8*inv*wf(p[0]+lid+512u)+s[p[3]+lid+512u];
  float h9=t9*inv*wf(p[0]+lid+576u)+s[p[3]+lid+576u];
  s[p[3]+lid]=h0;s[p[3]+lid+64u]=h1;s[p[3]+lid+128u]=h2;s[p[3]+lid+192u]=h3;s[p[3]+lid+256u]=h4;
  s[p[3]+lid+320u]=h5;s[p[3]+lid+384u]=h6;s[p[3]+lid+448u]=h7;s[p[3]+lid+512u]=h8;s[p[3]+lid+576u]=h9;
  float ss2=h0*h0+h1*h1+h2*h2+h3*h3+h4*h4+h5*h5+h6*h6+h7*h7+h8*h8+h9*h9;
  float inv2=inversesqrt(subgroupAdd(ss2)/640.+1e-6);
  uint nw=p[0]+p[6];
  s[p[7]+lid]=h0*inv2*wf(nw+lid);s[p[7]+lid+64u]=h1*inv2*wf(nw+lid+64u);
  s[p[7]+lid+128u]=h2*inv2*wf(nw+lid+128u);s[p[7]+lid+192u]=h3*inv2*wf(nw+lid+192u);
  s[p[7]+lid+256u]=h4*inv2*wf(nw+lid+256u);s[p[7]+lid+320u]=h5*inv2*wf(nw+lid+320u);
  s[p[7]+lid+384u]=h6*inv2*wf(nw+lid+384u);s[p[7]+lid+448u]=h7*inv2*wf(nw+lid+448u);
  s[p[7]+lid+512u]=h8*inv2*wf(nw+lid+512u);s[p[7]+lid+576u]=h9*inv2*wf(nw+lid+576u);
  return;
#else
  const int CH=((WIDTH/4+63)/64);
  vec4 h[CH]; float ss=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){vec4 v=read4(p[2]+j);h[k]=v;ss+=dot(v,v);}}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  float ss2=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   vec4 hv=h[k]*inv*wt+read4(p[3]+j);
   h[k]=hv; put4(p[3]+j,hv); ss2+=dot(hv,hv);
  }}
  float inv2=inversesqrt(subgroupAdd(ss2)/float(d)+1e-6);
  uint nw=p[0]+p[6];
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 wt=vec4(wf(nw+j),wf(nw+j+1u),wf(nw+j+2u),wf(nw+j+3u));
   put4(p[7]+j,h[k]*inv2*wt);
  }}
  return;
#endif
#else
  float ss=0.;
  for(uint j=lid*4u;j<d;j+=256u){vec4 v=read4(p[2]+j);ss+=dot(v,v);}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  float ss2=0.;
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   vec4 h=read4(p[2]+j)*inv*wt+read4(p[3]+j);
   put4(p[3]+j,h); ss2+=dot(h,h);
  }
  float inv2=inversesqrt(subgroupAdd(ss2)/float(d)+1e-6);
  uint nw=p[0]+p[6];
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 h=read4(p[3]+j);
   vec4 wt=vec4(wf(nw+j),wf(nw+j+1u),wf(nw+j+2u),wf(nw+j+3u));
   put4(p[7]+j,h*inv2*wt);
  }
  return;
#endif
 }
 if(p[5]==1u){
#ifdef FIXED
#if WIDTH==640
  float h0=s[p[2]+lid]+s[p[3]+lid],h1=s[p[2]+lid+64u]+s[p[3]+lid+64u],h2=s[p[2]+lid+128u]+s[p[3]+lid+128u];
  float h3=s[p[2]+lid+192u]+s[p[3]+lid+192u],h4=s[p[2]+lid+256u]+s[p[3]+lid+256u],h5=s[p[2]+lid+320u]+s[p[3]+lid+320u];
  float h6=s[p[2]+lid+384u]+s[p[3]+lid+384u],h7=s[p[2]+lid+448u]+s[p[3]+lid+448u],h8=s[p[2]+lid+512u]+s[p[3]+lid+512u];
  float h9=s[p[2]+lid+576u]+s[p[3]+lid+576u];
  s[p[3]+lid]=h0;s[p[3]+lid+64u]=h1;s[p[3]+lid+128u]=h2;s[p[3]+lid+192u]=h3;s[p[3]+lid+256u]=h4;
  s[p[3]+lid+320u]=h5;s[p[3]+lid+384u]=h6;s[p[3]+lid+448u]=h7;s[p[3]+lid+512u]=h8;s[p[3]+lid+576u]=h9;
  float ss=h0*h0+h1*h1+h2*h2+h3*h3+h4*h4+h5*h5+h6*h6+h7*h7+h8*h8+h9*h9;
  float inv=inversesqrt(subgroupAdd(ss)/640.+1e-6);
  s[p[6]+lid]=h0*inv*wf(p[0]+lid);s[p[6]+lid+64u]=h1*inv*wf(p[0]+lid+64u);
  s[p[6]+lid+128u]=h2*inv*wf(p[0]+lid+128u);s[p[6]+lid+192u]=h3*inv*wf(p[0]+lid+192u);
  s[p[6]+lid+256u]=h4*inv*wf(p[0]+lid+256u);s[p[6]+lid+320u]=h5*inv*wf(p[0]+lid+320u);
  s[p[6]+lid+384u]=h6*inv*wf(p[0]+lid+384u);s[p[6]+lid+448u]=h7*inv*wf(p[0]+lid+448u);
  s[p[6]+lid+512u]=h8*inv*wf(p[0]+lid+512u);s[p[6]+lid+576u]=h9*inv*wf(p[0]+lid+576u);
  return;
#elif WIDTH==2048
  vec4 h0=read4(p[2]+lid*4u)+read4(p[3]+lid*4u);
  vec4 h1=read4(p[2]+lid*4u+256u)+read4(p[3]+lid*4u+256u);
  vec4 h2=read4(p[2]+lid*4u+512u)+read4(p[3]+lid*4u+512u);
  vec4 h3=read4(p[2]+lid*4u+768u)+read4(p[3]+lid*4u+768u);
  vec4 h4=read4(p[2]+lid*4u+1024u)+read4(p[3]+lid*4u+1024u);
  vec4 h5=read4(p[2]+lid*4u+1280u)+read4(p[3]+lid*4u+1280u);
  vec4 h6=read4(p[2]+lid*4u+1536u)+read4(p[3]+lid*4u+1536u);
  vec4 h7=read4(p[2]+lid*4u+1792u)+read4(p[3]+lid*4u+1792u);
  float ss=dot(h0,h0)+dot(h1,h1)+dot(h2,h2)+dot(h3,h3)+dot(h4,h4)+dot(h5,h5)+dot(h6,h6)+dot(h7,h7);
  float inv=inversesqrt(subgroupAdd(ss)/2048.+1e-6);
  put4(p[3]+lid*4u,h0);
  put4(p[6]+lid*4u,h0*inv*vec4(wf(p[0]+lid*4u),wf(p[0]+lid*4u+1u),wf(p[0]+lid*4u+2u),wf(p[0]+lid*4u+3u)));
  put4(p[3]+lid*4u+256u,h1);
  put4(p[6]+lid*4u+256u,h1*inv*vec4(wf(p[0]+lid*4u+256u),wf(p[0]+lid*4u+256u+1u),wf(p[0]+lid*4u+256u+2u),wf(p[0]+lid*4u+256u+3u)));
  put4(p[3]+lid*4u+512u,h2);
  put4(p[6]+lid*4u+512u,h2*inv*vec4(wf(p[0]+lid*4u+512u),wf(p[0]+lid*4u+512u+1u),wf(p[0]+lid*4u+512u+2u),wf(p[0]+lid*4u+512u+3u)));
  put4(p[3]+lid*4u+768u,h3);
  put4(p[6]+lid*4u+768u,h3*inv*vec4(wf(p[0]+lid*4u+768u),wf(p[0]+lid*4u+768u+1u),wf(p[0]+lid*4u+768u+2u),wf(p[0]+lid*4u+768u+3u)));
  put4(p[3]+lid*4u+1024u,h4);
  put4(p[6]+lid*4u+1024u,h4*inv*vec4(wf(p[0]+lid*4u+1024u),wf(p[0]+lid*4u+1024u+1u),wf(p[0]+lid*4u+1024u+2u),wf(p[0]+lid*4u+1024u+3u)));
  put4(p[3]+lid*4u+1280u,h5);
  put4(p[6]+lid*4u+1280u,h5*inv*vec4(wf(p[0]+lid*4u+1280u),wf(p[0]+lid*4u+1280u+1u),wf(p[0]+lid*4u+1280u+2u),wf(p[0]+lid*4u+1280u+3u)));
  put4(p[3]+lid*4u+1536u,h6);
  put4(p[6]+lid*4u+1536u,h6*inv*vec4(wf(p[0]+lid*4u+1536u),wf(p[0]+lid*4u+1536u+1u),wf(p[0]+lid*4u+1536u+2u),wf(p[0]+lid*4u+1536u+3u)));
  put4(p[3]+lid*4u+1792u,h7);
  put4(p[6]+lid*4u+1792u,h7*inv*vec4(wf(p[0]+lid*4u+1792u),wf(p[0]+lid*4u+1792u+1u),wf(p[0]+lid*4u+1792u+2u),wf(p[0]+lid*4u+1792u+3u)));
  return;
#else
  const int CH=((WIDTH/4+63)/64);
  vec4 h[CH]; float ss=0.;
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){vec4 v=read4(p[2]+j)+read4(p[3]+j);h[k]=v;ss+=dot(v,v);}}
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  for(int k=0;k<CH;k++){uint j=lid*4u+256u*uint(k);if(j<d){
   vec4 v=h[k]; put4(p[3]+j,v);
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   put4(p[6]+j,v*inv*wt);
  }}
  return;
#endif
#else
  float ss=0.;
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 v=read4(p[2]+j)+read4(p[3]+j);
   put4(p[3]+j,v); ss+=dot(v,v);
  }
  float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
  for(uint j=lid*4u;j<d;j+=256u){
   vec4 v=read4(p[3]+j);
   vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
   put4(p[6]+j,v*inv*wt);
  }
  return;
#endif
 }
 float ss=0;
 for(uint j=lid*4u;j<d;j+=256u){vec4 v=read4(p[2]+j);ss+=dot(v,v);}
 float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
 for(uint j=lid*4u;j<d;j+=256u){
  vec4 v=read4(p[2]+j);
  vec4 wt=vec4(wf(p[0]+j),wf(p[0]+j+1u),wf(p[0]+j+2u),wf(p[0]+j+3u));
  vec4 h=v*inv*wt;
  if(p[4]!=0u) put4(p[3]+j,h+read4(p[3]+j));
  else put4(p[3]+j,h);
 }
}
