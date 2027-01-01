shared float q[128],k[128];
float convat(uint base,uint c,uint cw,inout vec3 st){
 float xv=s[base+c]; uint c4=cw+4u*c;
 vec4 wv=vec4(wf(c4),wf(c4+1u),wf(c4+2u),wf(c4+3u));
 float vv=dot(vec4(st,xv),wv); st=vec3(st.y,st.z,xv);
 return vv*sig(vv);
}
void main(){
 uint h=gx,heads=p[1],o=p[0],idx=128u*h+lid;
 uint start=p[2]+h*16384u+lid;
 bool fused=p[5]!=0u, fusedLayout=p[6]!=0u;
 uint cw=o+2u*heads+128u,cs=p[3],channels=p[4],width=heads*128u;
 uint cq0=128u*h+lid,cq1=cq0+64u,ck0=2048u+cq0,ck1=ck0+64u,cv0=4096u+cq0,cv1=cv0+64u;
 vec3 s0=vec3(0),s1=vec3(0),s2=vec3(0),s3=vec3(0),s4=vec3(0),s5=vec3(0);
 vec4 wq0=vec4(0),wq1=vec4(0),wk0=vec4(0),wk1=vec4(0),wv0=vec4(0),wv1=vec4(0);
 if(fused){
  wq0=vec4(wf(cw+4u*cq0),wf(cw+4u*cq0+1u),wf(cw+4u*cq0+2u),wf(cw+4u*cq0+3u));
  wq1=vec4(wf(cw+4u*cq1),wf(cw+4u*cq1+1u),wf(cw+4u*cq1+2u),wf(cw+4u*cq1+3u));
  wk0=vec4(wf(cw+4u*ck0),wf(cw+4u*ck0+1u),wf(cw+4u*ck0+2u),wf(cw+4u*ck0+3u));
  wk1=vec4(wf(cw+4u*ck1),wf(cw+4u*ck1+1u),wf(cw+4u*ck1+2u),wf(cw+4u*ck1+3u));
  wv0=vec4(wf(cw+4u*cv0),wf(cw+4u*cv0+1u),wf(cw+4u*cv0+2u),wf(cw+4u*cv0+3u));
  wv1=vec4(wf(cw+4u*cv1),wf(cw+4u*cv1+1u),wf(cw+4u*cv1+2u),wf(cw+4u*cv1+3u));
  if(POSB>0u){
   uint a;
   a=cs+cq0*3u; s0=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cq1*3u; s1=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck0*3u; s2=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+ck1*3u; s3=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv0*3u; s4=vec3(s[a],s[a+1u],s[a+2u]);
   a=cs+cv1*3u; s5=vec3(s[a],s[a+1u],s[a+2u]);
  }
 }
 for(uint jj=0;jj<8u;jj++){
  uint ppos=POSB+jj;
  uint qo=roff(Q,jj);
  vec2 va,vb,vv;
  if(fusedLayout){
   float q0=convat(qo,cq0,cw,s0),q1=convat(qo,cq1,cw,s1);
   float k0=convat(qo,ck0,cw,s2),k1=convat(qo,ck1,cw,s3);
   float v0=convat(qo,cv0,cw,s4),v1=convat(qo,cv1,cw,s5);
   va=vec2(q0,q1); vb=vec2(k0,k1); vv=vec2(v0,v1);
  }else{
   if(fused){
    uint a;
    a=qo+cq0; float x=s[a]; float v=dot(vec4(s0,x),wq0); s[a]=v*sig(v); s0=vec3(s0.y,s0.z,x);
    a=qo+cq1; x=s[a]; v=dot(vec4(s1,x),wq1); s[a]=v*sig(v); s1=vec3(s1.y,s1.z,x);
    a=qo+ck0; x=s[a]; v=dot(vec4(s2,x),wk0); s[a]=v*sig(v); s2=vec3(s2.y,s2.z,x);
    a=qo+ck1; x=s[a]; v=dot(vec4(s3,x),wk1); s[a]=v*sig(v); s3=vec3(s3.y,s3.z,x);
    a=qo+cv0; x=s[a]; v=dot(vec4(s4,x),wv0); s[a]=v*sig(v); s4=vec3(s4.y,s4.z,x);
    a=qo+cv1; x=s[a]; v=dot(vec4(s5,x),wv1); s[a]=v*sig(v); s5=vec3(s5.y,s5.z,x);
   }
   uint j=qo+128u*(h/(heads/16u))+lid;
   va=vec2(s[j],s[j+64u]); vb=vec2(s[j+2048u],s[j+2112u]);
   vv=vec2(s[qo+4096u+idx],s[qo+4160u+idx]);
  }
  va*=inversesqrt(subgroupAdd(dot(va,va))+1e-6)*0.0883883476483;
  vb*=inversesqrt(subgroupAdd(dot(vb,vb))+1e-6);
  q[lid]=va.x;q[lid+64u]=va.y;k[lid]=vb.x;k[lid+64u]=vb.y;
  barrier();
  float t0,beta; vec2 z;
  if(fusedLayout){
   uint zoff=qo+channels,boff=zoff+width,aoff=boff+heads;
   t0=s[aoff+h]+wf(o+heads+h);
   beta=sig(s[boff+h]);
   z=vec2(s[zoff+idx],s[zoff+idx+64u]);
  }else{
   t0=s[roff(A,jj)+h]+wf(o+heads+h);
   beta=sig(s[roff(B,jj)+h]);
   z=vec2(s[roff(Z,jj)+idx],s[roff(Z,jj)+64u+idx]);
  }
  float decay=exp(-exp(wf(o+h))*(max(t0,0.)+log(1.+exp(-abs(t0)))));
  vec2 mem=vec2(0);
  if(ppos>0u)for(uint r=0;r<128u;r+=4u){
   uint i=start+r*128u;
   vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
   vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
   mem+=k[r]*vec2(a0.x,a0.y)+k[r+1u]*vec2(a0.z,a0.w)+k[r+2u]*vec2(b0.x,b0.y)+k[r+3u]*vec2(b0.z,b0.w);
  }
  vec2 dv=(vv-mem*decay)*beta;
  vec2 y=vec2(0);
  for(uint r=0;r<128u;r+=4u){
   uint i=start+r*128u;
   vec2 t0v=k[r]*dv,t1v=k[r+1u]*dv,t2v=k[r+2u]*dv,t3v=k[r+3u]*dv;
   if(ppos>0u){
    vec4 a0=vec4(s[i],s[i+64u],s[i+128u],s[i+192u]);
    vec4 b0=vec4(s[i+256u],s[i+320u],s[i+384u],s[i+448u]);
    t0v+=vec2(a0.x,a0.y)*decay;t1v+=vec2(a0.z,a0.w)*decay;t2v+=vec2(b0.x,b0.y)*decay;t3v+=vec2(b0.z,b0.w)*decay;
   }
   s[i]=t0v.x;s[i+64u]=t0v.y;s[i+128u]=t1v.x;s[i+192u]=t1v.y;
   s[i+256u]=t2v.x;s[i+320u]=t2v.y;s[i+384u]=t3v.x;s[i+448u]=t3v.y;
   y+=q[r]*t0v+q[r+1u]*t1v+q[r+2u]*t2v+q[r+3u]*t3v;
  }
  y*=inversesqrt(subgroupAdd(dot(y,y))/128.+1e-6);
  uint n=o+2u*heads+lid;
  y*=vec2(wf(n),wf(n+64u))*z/(1.+exp(-z));
  s[roff(ATT,jj)+idx]=y.x;s[roff(ATT,jj)+idx+64u]=y.y;
  barrier();
 }
 if(fused){
  uint a;
  a=cs+cq0*3u; s[a]=s0.x;s[a+1u]=s0.y;s[a+2u]=s0.z;
  a=cs+cq1*3u; s[a]=s1.x;s[a+1u]=s1.y;s[a+2u]=s1.z;
  a=cs+ck0*3u; s[a]=s2.x;s[a+1u]=s2.y;s[a+2u]=s2.z;
  a=cs+ck1*3u; s[a]=s3.x;s[a+1u]=s3.y;s[a+2u]=s3.z;
  a=cs+cv0*3u; s[a]=s4.x;s[a+1u]=s4.y;s[a+2u]=s4.z;
  a=cs+cv1*3u; s[a]=s5.x;s[a+1u]=s5.y;s[a+2u]=s5.z;
 }
}
