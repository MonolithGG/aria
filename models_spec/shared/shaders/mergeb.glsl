void main(){
 uint d=p[0],off=roff(PART,gy)+gx*p[2]*260u;
 float peak=subgroupMax(lid<p[2]?s[off+260u*lid+256]:-3.402823e38);
 float total=0.;vec4 acc=vec4(0);
 for(uint j=0;j<p[2];j++){
  uint k=off+260u*j;
  float gain=exp(s[k+256]-peak);
  total+=s[k+257]*gain;acc+=read4(k+4u*lid)*gain;
 }
 for(uint j=0;j<d/64;j++){
  uint i=lid*(d/64)+j;
#ifdef MERGE_ARCH
#if MERGE_ARCH==1
  float gate=sig(s[roff(Q,gy)+(2u*gx+1u)*d+i]);
#else
  float gate=1.;
#endif
#else
  float gate=p[1]!=0?sig(s[roff(Q,gy)+(2u*gx+1u)*d+i]):1.;
#endif
  s[roff(ATT,gy)+gx*d+i]=acc[j]/total*gate;
 }
}
