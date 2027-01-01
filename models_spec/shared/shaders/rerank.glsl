void main(){
 if(p[4]!=0u){
  // One candidate per 64 consecutive vocabulary rows, selected directly from LOGITS.
  uint row=group*64u+lid;
  float score=s[LOGITS+row];
  float best=subgroupMax(score);
  uint token=subgroupMin(score==best?row:0xffffffffu);
  if(t[9]==0u){
   if(p[6]!=0u && lid==0u){s[MAXIMA+group*2]=best;s[MAXIMA+group*2+1]=float(token);}
   return;
  }
  if(token<p[2]||token>=p[2]+p[3])return;
  uint start=(token-p[2])*p[1];
  float sum=0.;
  for(uint i=lid*4u;i<p[1];i+=256u){
   vec4 v=read4(N+i);
   if(p[5]!=0u) v*=vec4(wf(p[5]+i),wf(p[5]+i+1u),wf(p[5]+i+2u),wf(p[5]+i+3u));
   sum+=dot(bf4(p[0],start+i),v);
  }
  sum=subgroupAdd(sum);
  if(lid==0u){s[MAXIMA+group*2]=sum;s[MAXIMA+group*2+1]=float(token);}
  return;
 }
 uint token=uint(s[MAXIMA+group*2+1]);
 if(token<p[2] || token>=p[2]+p[3])return;
 uint start=(token-p[2])*p[1];
 float sum=0.;
 for(uint i=lid*4u;i<p[1];i+=256u)sum+=dot(bf4(p[0],start+i),read4(N+i));
 sum=subgroupAdd(sum);
 if(lid==0) s[MAXIMA+group*2]=sum;
}
