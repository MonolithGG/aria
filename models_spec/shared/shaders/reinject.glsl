// Recurrence boundary for Pascal: h = residual + ffn_out; save h0 or add alpha*h0 + e; RMSNorm for next block.
void main(){
 uint d=p[1], src=p[2], res=p[3], h0=p[4], outN=p[5];
 float alpha=uintBitsToFloat(p[6]);
 bool save=p[7]==0u;
 uint wbase=p[0];
 float ss=0.;
 for(uint j=lid*4u;j<d;j+=256u){
  vec4 v=read4(src+j)+read4(res+j);
  if(save) put4(h0+j,v);
  vec4 e=vec4(wf(wbase+d+j),wf(wbase+d+j+1u),wf(wbase+d+j+2u),wf(wbase+d+j+3u));
  vec4 z=save ? v*alpha+e : v+read4(h0+j)*alpha+e;
  put4(res+j,z);
  ss+=dot(z,z);
 }
 float inv=inversesqrt(subgroupAdd(ss)/float(d)+1e-6);
 for(uint j=lid*4u;j<d;j+=256u){
  vec4 v=read4(res+j);
  vec4 wt=vec4(wf(wbase+j),wf(wbase+j+1u),wf(wbase+j+2u),wf(wbase+j+3u));
  put4(outN+j,v*inv*wt);
 }
}
