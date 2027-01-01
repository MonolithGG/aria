void main(){
 uint row=group,src=p[3],dst=p[4]+row,width=p[2];
 if(p[5]!=0){
  uint j=row/p[5],expert=uint(s[CHOICE+j]);
  if(expert<p[6]||expert>=p[6]+p[7])return;
  src+=j*p[8]; dst=p[4]+j*p[9]+row%p[5];
  row=(expert-p[6])*p[5]+row%p[5];
 }
 uint start=p[0]+row*(width*BITS/32u);
 float sum=0;
 for(uint i=lid*8;i<width;i+=512){
  vec4 a=read4(src+i),b=read4(src+i+4);
#if BITS==4
  uint x=w[start+i/8];
  vec4 lo=unpackUnorm4x8(x&0x0f0f0f0fu)*255.-8.;
  vec4 hi=unpackUnorm4x8((x>>4)&0x0f0f0f0fu)*255.-8.;
  sum+=(dot(a,lo)+dot(b,hi))*wf(p[1]+row*(width/64)+i/64);
#elif BITS==8
  sum+=dot(a,unpackUnorm4x8(w[start+i/4])*255.-128.)+dot(b,unpackUnorm4x8(w[start+i/4+1])*255.-128.);
#else
  uint k=start+i/2;
  uvec4 z=uvec4(w[k],w[k+1],w[k+2],w[k+3]);
  vec4 lo=uintBitsToFloat(z<<16),hi=uintBitsToFloat(z&0xffff0000u);
  sum+=dot(vec4(a.xz,b.xz),lo)+dot(vec4(a.yw,b.yw),hi);
#endif
 }
 sum=subgroupAdd(sum);
#if BITS==8
 sum*=wf(p[1]+row);
#endif
 if(lid==0)s[dst]=sum;
}
