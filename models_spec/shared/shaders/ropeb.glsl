#ifdef HEAD_DIM
void main(){
 const uint nh=p[1],nk=p[2],d=HEAD_DIM,rd=ROT_DIM;
 bool key=gx>=nh;
 uint h=key?gx-nh:gx;
 uint ppos=POSB+gy;
 uint src=key?roff(K,gy)+h*d:roff(Q,gy)+h*d*(1u+uint(ARCH));
 uint kv=p[6]+(ppos%p[7])*2u*nk*d;
 uint dst=key?kv+h*d:src;
 uint tab=p[8]+ppos*rd, halfRot=rd/2u;
#if HEAD_DIM==256 && ROT_DIM==256
 float v0=s[src+lid],v1=s[src+lid+64u],v2=s[src+lid+128u],v3=s[src+lid+192u];
#ifndef SKIP_NORM
 float sum=v0*v0+v1*v1+v2*v2+v3*v3;
 float inv=inversesqrt(subgroupAdd(sum)/float(d)+1e-6);
 uint nw=p[0]+(key?d:0u);
 v0*=inv*wf(nw+lid); v1*=inv*wf(nw+lid+64u); v2*=inv*wf(nw+lid+128u); v3*=inv*wf(nw+lid+192u);
#endif
 float c0=wf(tab+lid),s0=wf(tab+halfRot+lid);
 float a0=v0; v0=a0*c0-v2*s0; v2=v2*c0+a0*s0;
 float c1=wf(tab+lid+64u),s1=wf(tab+halfRot+lid+64u);
 float a1=v1; v1=a1*c1-v3*s1; v3=v3*c1+a1*s1;
 s[dst+lid]=v0; s[dst+lid+64u]=v1; s[dst+lid+128u]=v2; s[dst+lid+192u]=v3;
 if(key){
  uint vo=roff(V,gy)+h*d;
  s[dst+nk*d+lid]=s[vo+lid]; s[dst+nk*d+lid+64u]=s[vo+lid+64u];
  s[dst+nk*d+lid+128u]=s[vo+lid+128u]; s[dst+nk*d+lid+192u]=s[vo+lid+192u];
 }
#elif HEAD_DIM==128 && ROT_DIM==128
 float v0=s[src+lid],v1=s[src+lid+64u];
#ifndef SKIP_NORM
 float inv=inversesqrt(subgroupAdd(v0*v0+v1*v1)/float(d)+1e-6);
 uint nw=p[0]+(key?d:0u);
 v0*=inv*wf(nw+lid); v1*=inv*wf(nw+lid+64u);
#endif
 float c=wf(tab+lid),sn=wf(tab+halfRot+lid);
 float a=v0; v0=a*c-v1*sn; v1=v1*c+a*sn;
 s[dst+lid]=v0; s[dst+lid+64u]=v1;
 if(key){ uint vo=roff(V,gy)+h*d; s[dst+nk*d+lid]=s[vo+lid]; s[dst+nk*d+lid+64u]=s[vo+lid+64u]; }
#elif HEAD_DIM==256 && ROT_DIM==64
 float v0=s[src+lid],v1=s[src+lid+64u],v2=s[src+lid+128u],v3=s[src+lid+192u];
#ifndef SKIP_NORM
 float sum=v0*v0+v1*v1+v2*v2+v3*v3;
 float inv=inversesqrt(subgroupAdd(sum)/float(d)+1e-6);
 uint nw=p[0]+(key?d:0u);
 v0*=inv*wf(nw+lid); v1*=inv*wf(nw+lid+64u); v2*=inv*wf(nw+lid+128u); v3*=inv*wf(nw+lid+192u);
#endif
 uint k=lid&31u;
 float c=wf(tab+k),sn=wf(tab+halfRot+k);
 v0=v0*c+(lid<32u?-1.:1.)*subgroupShuffleXor(v0,32u)*sn;
 s[dst+lid]=v0; s[dst+lid+64u]=v1; s[dst+lid+128u]=v2; s[dst+lid+192u]=v3;
 if(key){
  uint vo=roff(V,gy)+h*d;
  s[dst+nk*d+lid]=s[vo+lid]; s[dst+nk*d+lid+64u]=s[vo+lid+64u];
  s[dst+nk*d+lid+128u]=s[vo+lid+128u]; s[dst+nk*d+lid+192u]=s[vo+lid+192u];
 }
#endif
}
#else
void main(){
 uint nh=p[1],nk=p[2],d=p[3],rd=p[4];
 bool key=gx>=nh;
 uint h=key?gx-nh:gx;
 uint ppos=POSB+gy;
 uint src=key?roff(K,gy)+h*d:roff(Q,gy)+h*d*(1u+p[5]);
 uint kv=p[6]+(ppos%p[7])*2u*nk*d;
 uint dst=key?kv+h*d:src;
 float x[4],sum=0.;
 for(uint j=0;j<d/64;j++){
  float v=s[src+lid+64u*j];x[j]=v;sum+=v*v;
 }
 float inv=inversesqrt(subgroupAdd(sum)/float(d)+1e-6);
 for(uint j=0;j<d/64;j++)x[j]*=inv*wf(p[0]+(key?d:0u)+lid+64u*j);
 if(p[9]!=0u){
  uint tab=p[8]+ppos*rd, halfRot=rd/2u;
  if(rd==64){
   uint k=lid&31u;
   float c=wf(tab+k), sn=wf(tab+halfRot+k);
   x[0]=x[0]*c+(lid<32?-1.:1.)*subgroupShuffleXor(x[0],32u)*sn;
  }else{
   for(uint j=0;j<rd/128;j++){
    uint b=j+rd/128, k=lid+64u*j;
    float c=wf(tab+k), sn=wf(tab+halfRot+k);
    float a=x[j];x[j]=a*c-x[b]*sn;x[b]=x[b]*c+a*sn;
   }
  }
 }else if(rd==64){
  float angle=float(ppos)*wf(p[0]+2u*d+lid%32u);
  x[0]=x[0]*cos(angle)+(lid<32?-1.:1.)*subgroupShuffleXor(x[0],32u)*sin(angle);
 }else{
  for(uint j=0;j<rd/128;j++){
   uint b=j+rd/128;
   float angle=float(ppos)*wf(p[0]+2u*d+lid+64u*j);
   float a=x[j];x[j]=a*cos(angle)-x[b]*sin(angle);x[b]=x[b]*cos(angle)+a*sin(angle);
  }
 }
 for(uint j=lid;j<d;j+=64){
  s[dst+j]=x[j/64];
  if(key)s[dst+nk*d+j]=s[roff(V,gy)+h*d+j];
 }
}
#endif
