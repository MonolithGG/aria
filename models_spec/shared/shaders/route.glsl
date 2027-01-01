void main(){
 float sum=0.,peak=0.;
 for(uint j=0;j<p[1];j++){
  float best=-3.402823e38;uint index=0;
  for(uint i=lid;i<p[0];i+=64)if(s[ROUTE+i]>best){best=s[ROUTE+i];index=i;}
  float top=subgroupMax(best);
  uint winner=subgroupMin(top==best?index:0xffffffffu);
  if(j==0)peak=top;
  float score=exp(top-peak);sum+=score;
  if(lid==0){s[CHOICE+j]=float(winner);s[CHOICE+16+j]=score;s[ROUTE+winner]=-3.402823e38;}
  memoryBarrierBuffer();barrier();
 }
 if(lid==0)for(uint j=0;j<p[1];j++)s[CHOICE+16+j]/=sum;
}
