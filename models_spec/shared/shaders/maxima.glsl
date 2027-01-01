void main(){
 float best=-3.402823e38;uint idx=0;
 for(uint i=group*256+lid;i<min(group*256+256,p[0]);i+=64){
  float v=s[LOGITS+i];
  if(v>best){best=v;idx=i;}
 }
 float top=subgroupMax(best);
 uint winner=subgroupMin(best==top?idx:0xffffffffu);
 if(lid==0){s[MAXIMA+group*2]=top;s[MAXIMA+group*2+1]=float(winner);}
}
