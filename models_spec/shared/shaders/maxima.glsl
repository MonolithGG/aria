void main(){
 float best=-3.402823e38;uint idx=0;
 if(p[1]!=0u){
  uint i=group*64u+lid;
  if(i<p[0]){best=s[LOGITS+i];idx=i;}
 }else{
  for(uint i=group*256u+lid;i<min(group*256u+256u,p[0]);i+=64u){
   float v=s[LOGITS+i];
   if(v>best){best=v;idx=i;}
  }
 }
 float top=subgroupMax(best);
 uint winner=subgroupMin(best==top?idx:0xffffffffu);
 if(lid==0u){s[MAXIMA+group*2]=top;s[MAXIMA+group*2+1]=float(winner);}
}
