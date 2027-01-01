shared float q[128],k[128];
float convch(uint base,uint c,uint cw,inout vec3 st){
 float xv=s[base+c]; uint c4=cw+4u*c;
 vec4 wv=vec4(wf(c4),wf(c4+1u),wf(c4+2u),wf(c4+3u));
 float vv=dot(vec4(st,xv),wv); st=vec3(st.y,st.z,xv);
 return vv*sig(vv);
}
#define CONVCH(c,st) { uint cc_=c; float xv_=s[Q+cc_]; uint cw_=cw+4u*cc_; vec4 wv_=vec4(wf(cw_),wf(cw_+1u),wf(cw_+2u),wf(cw_+3u)); float vv_=dot(vec4(st,xv_),wv_); s[Q+cc_]=vv_*sig(vv_); st=vec3(st.y,st.z,xv_); }
void main(){
 uint h=group,heads=p[1],o=p[0],idx=128u*h+lid;
 if(p[5]!=0u && p[6]!=0u){
  uint cw=o+2u*heads+128u,cs=p[3],channels=p[4],width=heads*128u;
  uint cq0=128u*h+lid,cq1=cq0+64u,ck0=2048u+cq0,ck1=ck0+64u,cv0=4096u+cq0,cv1=cv0+64u;
  vec3 s0=vec3(0),s1=vec3(0),s2=vec3(0),s3=vec3(0),s4=vec3(0),s5=vec3(0);
  if(pos>0u){
   uint a;
   a=cs+cq0*3u; s0=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cq1*3u; s1=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck0*3u; s2=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck1*3u; s3=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv0*3u; s4=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv1*3u; s5=vec3(s[a],s[a+1u],s[a+2u]);
  }
  float q0=convch(Q,cq0,cw,s0),q1=convch(Q,cq1,cw,s1);
  float k0=convch(Q,ck0,cw,s2),k1=convch(Q,ck1,cw,s3);
  float v0=convch(Q,cv0,cw,s4),v1=convch(Q,cv1,cw,s5);
  uint a;
  a=cs+cq0*3u; s[a]=s0.x;s[a+1u]=s0.y;s[a+2u]=s0.z;
  a=cs+cq1*3u; s[a]=s1.x;s[a+1u]=s1.y;s[a+2u]=s1.z;
  a=cs+ck0*3u; s[a]=s2.x;s[a+1u]=s2.y;s[a+2u]=s2.z;
  a=cs+ck1*3u; s[a]=s3.x;s[a+1u]=s3.y;s[a+2u]=s3.z;
  a=cs+cv0*3u; s[a]=s4.x;s[a+1u]=s4.y;s[a+2u]=s4.z;
  a=cs+cv1*3u; s[a]=s5.x;s[a+1u]=s5.y;s[a+2u]=s5.z;
  vec2 va=vec2(q0,q1),vb=vec2(k0,k1);
  va*=inversesqrt(subgroupAdd(dot(va,va))+1e-6)*0.0883883476483;
  vb*=inversesqrt(subgroupAdd(dot(vb,vb))+1e-6);
  q[lid]=va.x;q[lid+64u]=va.y;k[lid]=vb.x;k[lid+64u]=vb.y;
  barrier();
  uint zoff=Q+channels,boff=zoff+width,aoff=boff+heads;
  float t0=s[aoff+h]+wf(o+heads+h);
  float decay=exp(-exp(wf(o+h))*(max(t0,0.)+log(1.+exp(-abs(t0)))));
  uint start=p[2]+h*16384u+lid;
  vec2 mem=vec2(0);
  if(pos>0u)for(uint r=0;r<128u;r+=4u){
   uint i=start+r*128u;
   vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
   vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
   mem+=k[r]*vec2(a0.x,a0.y)+k[r+1u]*vec2(a0.z,a0.w)+k[r+2u]*vec2(b0.x,b0.y)+k[r+3u]*vec2(b0.z,b0.w);
  }
  vec2 dv=(vec2(v0,v1)-mem*decay)*sig(s[boff+h]);
  vec2 y=vec2(0);
  for(uint r=0;r<128u;r+=4u){
   uint i=start+r*128u;
   vec2 t0v=k[r]*dv,t1v=k[r+1u]*dv,t2v=k[r+2u]*dv,t3v=k[r+3u]*dv;
   if(pos>0u){
    vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
    vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
    t0v+=vec2(a0.x,a0.y)*decay;t1v+=vec2(a0.z,a0.w)*decay;t2v+=vec2(b0.x,b0.y)*decay;t3v+=vec2(b0.z,b0.w)*decay;
   }
   s[i]=t0v.x;s[i+64u]=t0v.y;s[i+128u]=t1v.x;s[i+192u]=t1v.y;
   s[i+256u]=t2v.x;s[i+320u]=t2v.y;s[i+384u]=t3v.x;s[i+448u]=t3v.y;
   y+=q[r]*t0v+q[r+1u]*t1v+q[r+2u]*t2v+q[r+3u]*t3v;
  }
  y*=inversesqrt(subgroupAdd(dot(y,y))/128.+1e-6);
  vec2 z=vec2(s[zoff+idx],s[zoff+idx+64u]);
  uint n=o+2u*heads+lid;
  y*=vec2(wf(n),wf(n+64u))*z/(1.+exp(-z));
  s[ATT+idx]=y.x;s[ATT+idx+64u]=y.y;
  return;
 }
 if(p[5]!=0u){
  uint cw=o+2u*heads+128u,cs=p[3];
  uint cq0=128u*h+lid,cq1=cq0+64u,ck0=2048u+cq0,ck1=ck0+64u,cv0=4096u+cq0,cv1=cv0+64u;
  vec3 s0=vec3(0),s1=vec3(0),s2=vec3(0),s3=vec3(0),s4=vec3(0),s5=vec3(0);
  if(pos>0u){
   uint a;
   a=cs+cq0*3u; s0=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cq1*3u; s1=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck0*3u; s2=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck1*3u; s3=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv0*3u; s4=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv1*3u; s5=vec3(s[a],s[a+1u],s[a+2u]);
  }
  CONVCH(cq0,s0) CONVCH(cq1,s1) CONVCH(ck0,s2) CONVCH(ck1,s3) CONVCH(cv0,s4) CONVCH(cv1,s5)
  uint a;
  a=cs+cq0*3u; s[a]=s0.x;s[a+1u]=s0.y;s[a+2u]=s0.z;
  a=cs+cq1*3u; s[a]=s1.x;s[a+1u]=s1.y;s[a+2u]=s1.z;
  a=cs+ck0*3u; s[a]=s2.x;s[a+1u]=s2.y;s[a+2u]=s2.z;
  a=cs+ck1*3u; s[a]=s3.x;s[a+1u]=s3.y;s[a+2u]=s3.z;
  a=cs+cv0*3u; s[a]=s4.x;s[a+1u]=s4.y;s[a+2u]=s4.z;
  a=cs+cv1*3u; s[a]=s5.x;s[a+1u]=s5.y;s[a+2u]=s5.z;
 }
 uint j=Q+128u*(h/(heads/16u))+lid;
 vec2 a=vec2(s[j],s[j+64u]),b=vec2(s[j+2048u],s[j+2112u]);
 a*=inversesqrt(subgroupAdd(dot(a,a))+1e-6)*0.0883883476483;
 b*=inversesqrt(subgroupAdd(dot(b,b))+1e-6);
 q[lid]=a.x;q[lid+64u]=a.y;k[lid]=b.x;k[lid+64u]=b.y;
 barrier();
 float t0=s[A+h]+wf(o+heads+h);
 float decay=exp(-exp(wf(o+h))*(max(t0,0.)+log(1.+exp(-abs(t0)))));
 uint start=p[2]+h*16384u+lid;
 vec2 mem=vec2(0);
 if(pos>0u)for(uint r=0;r<128u;r+=4u){
  uint i=start+r*128u;
  vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
  vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
  mem+=k[r]*vec2(a0.x,a0.y)+k[r+1u]*vec2(a0.z,a0.w)+k[r+2u]*vec2(b0.x,b0.y)+k[r+3u]*vec2(b0.z,b0.w);
 }
 vec2 dv=(vec2(s[Q+4096u+idx],s[Q+4160u+idx])-mem*decay)*sig(s[B+h]);
 vec2 y=vec2(0);
 for(uint r=0;r<128u;r+=4u){
  uint i=start+r*128u;
  vec2 t0v=k[r]*dv,t1v=k[r+1u]*dv,t2v=k[r+2u]*dv,t3v=k[r+3u]*dv;
  if(pos>0u){
   vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
   vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
   t0v+=vec2(a0.x,a0.y)*decay;t1v+=vec2(a0.z,a0.w)*decay;t2v+=vec2(b0.x,b0.y)*decay;t3v+=vec2(b0.z,b0.w)*decay;
  }
  s[i]=t0v.x;s[i+64u]=t0v.y;s[i+128u]=t1v.x;s[i+192u]=t1v.y;
  s[i+256u]=t2v.x;s[i+320u]=t2v.y;s[i+384u]=t3v.x;s[i+448u]=t3v.y;
  y+=q[r]*t0v+q[r+1u]*t1v+q[r+2u]*t2v+q[r+3u]*t3v;
 }
 y*=inversesqrt(subgroupAdd(dot(y,y))/128.+1e-6);
 vec2 z=vec2(s[Z+idx],s[Z+idx+64u]);
 uint n=o+2u*heads+lid;
 y*=vec2(wf(n),wf(n+64u))*z/(1.+exp(-z));
 s[ATT+idx]=y.x;s[ATT+idx+64u]=y.y;
}
