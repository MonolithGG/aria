shared float q[128],k[128];
void main(){
 uint h=group,heads=p[1],o=p[0],idx=128*h+lid;
 uint j=Q+128*(h/(heads/16))+lid;
 vec2 a=vec2(s[j],s[j+64]),b=vec2(s[j+2048],s[j+2112]);
 a*=inversesqrt(subgroupAdd(dot(a,a))+1e-6)*0.0883883476483;
 b*=inversesqrt(subgroupAdd(dot(b,b))+1e-6);
 q[lid]=a.x;q[lid+64]=a.y;k[lid]=b.x;k[lid+64]=b.y;
 barrier();
 float t0=s[A+h]+wf(o+heads+h);
 float decay=exp(-exp(wf(o+h))*(max(t0,0.)+log(1.+exp(-abs(t0)))));
 uint start=p[2]+h*16384+lid;
 vec2 mem=vec2(0);
 if(pos>0)for(uint r=0;r<128;r++){
  uint i=start+r*128;mem+=k[r]*vec2(s[i],s[i+64]);
 }
 vec2 dv=(vec2(s[Q+4096+idx],s[Q+4160+idx])-mem*decay)*sig(s[B+h]);
 vec2 y=vec2(0);
 for(uint r=0;r<128;r++){
  uint i=start+r*128;
  vec2 state=k[r]*dv;
  if(pos>0)state+=vec2(s[i],s[i+64])*decay;
  s[i]=state.x;s[i+64]=state.y;y+=q[r]*state;
 }
 y*=inversesqrt(subgroupAdd(dot(y,y))/128.+1e-6);
 vec2 z=vec2(s[Z+idx],s[Z+idx+64]);
 uint n=o+2*heads+lid;
 y*=vec2(wf(n),wf(n+64))*z/(1.+exp(-z));
 s[ATT+idx]=y.x;s[ATT+idx+64]=y.y;
}
