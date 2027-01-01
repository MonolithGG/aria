void main(){
 uint nh=p[1],nk=p[2],d=p[3],rd=p[4];
 bool key=group>=nh;
 uint h=key?group-nh:group;
 uint src=key?K+h*d:Q+h*d*(1+p[5]);
 uint kv=p[6]+(pos%p[7])*2*nk*d;
 uint dst=key?kv+h*d:src;
 float x[4],sum=0.;
 for(uint j=0;j<d/64;j++){
  float v=s[src+lid+64*j]; x[j]=v; sum+=v*v;
 }
 float inv=inversesqrt(subgroupAdd(sum)/float(d)+1e-6);
 for(uint j=0;j<d/64;j++) x[j]*=inv*wf(p[0]+(key?d:0)+lid+64*j);
 if(rd==64){
  float angle=float(pos)*wf(p[0]+2*d+lid%32);
  x[0]=x[0]*cos(angle)+(lid<32?-1.:1.)*subgroupShuffleXor(x[0],32u)*sin(angle);
 }else{
  for(uint j=0;j<rd/128;j++){
   uint b=j+rd/128;
   float angle=float(pos)*wf(p[0]+2*d+lid+64*j);
   float a=x[j];x[j]=a*cos(angle)-x[b]*sin(angle);x[b]=x[b]*cos(angle)+a*sin(angle);
  }
 }
 for(uint j=lid;j<d;j+=64){
  s[dst+j]=x[j/64];
  if(key)s[dst+nk*d+j]=s[V+h*d+j];
 }
}
