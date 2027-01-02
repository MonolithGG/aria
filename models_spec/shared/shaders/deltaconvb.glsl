// Stage 1 of split DeltaNet (prefill-8): register-resident 1D causal conv + SiLU across 8 tokens (96 WGs).
void main(){
 uint c=gx*64u+lid;
 uint heads=p[1], o=p[0], cw=o+2u*heads+128u, cs=p[3];
 uint c4=cw+4u*c;
 vec4 wv=vec4(wf(c4),wf(c4+1u),wf(c4+2u),wf(c4+3u));
 uint a=cs+c*3u;
 vec3 st=(POSB>0u)?vec3(s[a],s[a+1u],s[a+2u]):vec3(0.0);
 uint qspan=rspan(Q), qbase0=t[8]+Q*8u+c;
 for(uint jj=0u;jj<8u;jj++){
  if(POSB+jj==0u) st=vec3(0.0);
  uint qi=qbase0+jj*qspan;
  float xv=s[qi];
  float vv=dot(vec4(st,xv),wv);
  s[qi]=vv*sig(vv);
  st=vec3(st.y,st.z,xv);
 }
 s[a]=st.x; s[a+1u]=st.y; s[a+2u]=st.z;
}
