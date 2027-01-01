void main(){
 float ss=0;
 for(uint j=lid;j<p[1];j+=64){float v=s[p[2]+j];ss+=v*v;}
 float inv=inversesqrt(subgroupAdd(ss)/float(p[1])+1e-6);
 for(uint j=lid;j<p[1];j+=64){
  float h=s[p[2]+j]*inv*wf(p[0]+j);
  s[p[3]+j]=p[4]!=0?h+s[p[3]+j]:h;
 }
}
