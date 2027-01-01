void main(){
 uint d=p[0],off=PART+group*p[2]*260;
 float peak=subgroupMax(lid<p[2]?s[off+260*lid+256]:-3.402823e38);
 float total=0.;vec4 acc=vec4(0);
 for(uint j=0;j<p[2];j++){
  uint k=off+260*j;
  float gain=exp(s[k+256]-peak);
  total+=s[k+257]*gain;acc+=read4(k+4*lid)*gain;
 }
 for(uint j=0;j<d/64;j++){
  uint i=lid*(d/64)+j;
#ifdef MERGE_ARCH
#if MERGE_ARCH==1
  float gate=sig(s[Q+(2*group+1)*d+i]);
#else
  float gate=1.;
#endif
#else
  float gate=p[1]!=0?sig(s[Q+(2*group+1)*d+i]):1.;
#endif
  s[ATT+group*d+i]=acc[j]/total*gate;
 }
}
