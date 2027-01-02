void main(){
#ifdef HEAD_DIM
 const uint d=HEAD_DIM,stride=d/64;
#else
 uint d=p[2],stride=d/64;
#endif
 uint parts=p[6],h=gx/parts;
 uint kdim=p[1]*d,kh=h/(p[0]/p[1]);
 uint ppos=POSB+gy;
 uint q=roff(Q,gy)+h*d*(1u+p[3])+stride*lid;
#ifdef HEAD_DIM
#if HEAD_DIM==256
 vec4 query=read4(q)*uintBitsToFloat(p[7]);
#else
 vec4 query=vec4(s[q],s[q+1],0,0)*uintBitsToFloat(p[7]);
#endif
#else
 vec4 query=(d==256?read4(q):vec4(s[q],s[q+1],0,0))*uintBitsToFloat(p[7]);
#endif
 float peak=-3.402823e38,total=0.;
 vec4 acc=vec4(0);
 uint ring=p[8]!=0u?p[8]:p[5];
 uint j0=ppos+1u-min(ppos+1u,p[5])+gx%parts;
 uint slot=(j0>=ring)?(j0%ring):j0;
 uint kvStep=2u*kdim, baseOff=p[4]+kh*d+lid*stride;
 for(uint j=j0;j<=ppos;j+=parts){
  uint k=baseOff+slot*kvStep;
  uint v=k+kdim;
#ifdef HEAD_DIM
#if HEAD_DIM==256
  float score=subgroupAdd(dot(query,read4(k)));
  vec4 val=read4(v);
#else
  float score=subgroupAdd(dot(query,vec4(s[k],s[k+1],0,0)));
  vec4 val=vec4(s[v],s[v+1],0,0);
#endif
#else
  float score=subgroupAdd(dot(query,d==256?read4(k):vec4(s[k],s[k+1],0,0)));
  vec4 val=d==256?read4(v):vec4(s[v],s[v+1],0,0);
#endif
  if(score>peak){
   float old=exp(peak-score);
   acc=acc*old+val; total=total*old+1.; peak=score;
  }else{
   float gain=exp(score-peak);
   acc+=val*gain; total+=gain;
  }
  slot+=parts;
  if(slot>=ring) slot-=ring;
 }
 uint off=roff(PART,gy)+260u*gx;
 put4(off+4u*lid,acc);
 if(lid==0u){s[off+256]=peak;s[off+257]=total;}
}
