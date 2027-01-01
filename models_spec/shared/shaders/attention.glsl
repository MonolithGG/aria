void main(){
 uint d=p[2],stride=d/64,parts=p[6],h=group/parts;
 uint kdim=p[1]*d,kh=h/(p[0]/p[1]);
 uint q=Q+h*d*(1+p[3])+stride*lid;
 vec4 query=(d==256?read4(q):vec4(s[q],s[q+1],0,0))*uintBitsToFloat(p[7]);
 float peak=-3.402823e38,total=0.;
 vec4 acc=vec4(0);
 for(uint j=pos+1-min(pos+1,p[5])+group%parts;j<=pos;j+=parts){
  uint k=p[4]+(j%p[5])*2*kdim+kh*d+lid*stride;
  uint v=k+kdim;
  float score=subgroupAdd(dot(query,d==256?read4(k):vec4(s[k],s[k+1],0,0)));
  float top=max(peak,score),gain=exp(score-top),old=exp(peak-top);
  acc=acc*old+(d==256?read4(v):vec4(s[v],s[v+1],0,0))*gain;
  total=total*old+gain;peak=top;
 }
 uint off=PART+260*group;
 put4(off+4*lid,acc);
 if(lid==0){s[off+256]=peak;s[off+257]=total;}
}
