// Batched top-k softmax router: one workgroup per position slot (gy).
void main(){
 uint ro=roff(ROUTE,gy), ch=roff(CHOICE,gy);
 float sum=0.,peak=0.;
 for(uint j=0;j<p[1];j++){
  float best=-3.402823e38; uint index=0;
  for(uint i=lid;i<p[0];i+=64u) if(s[ro+i]>best){best=s[ro+i];index=i;}
  float top=subgroupMax(best);
  uint winner=subgroupMin(top==best?index:0xffffffffu);
  if(j==0) peak=top;
  float score=exp(top-peak); sum+=score;
  if(lid==0){s[ch+j]=float(winner); s[ch+16u+j]=score; s[ro+winner]=-3.402823e38;}
  memoryBarrierBuffer(); barrier();
 }
 if(lid==0) for(uint j=0;j<p[1];j++) s[ch+16u+j]/=sum;
}
