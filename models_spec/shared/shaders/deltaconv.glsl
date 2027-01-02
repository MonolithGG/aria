// Stage 1 of split DeltaNet (decode): parallel 1D causal conv + SiLU across all 6144 channels (96 WGs).
void main(){
 uint c=gx*64u+lid;
 uint heads=p[1], o=p[0], cw=o+2u*heads+128u, cs=p[3];
 uint c4=cw+4u*c;
 vec4 wv=vec4(wf(c4),wf(c4+1u),wf(c4+2u),wf(c4+3u));
 uint a=cs+c*3u;
 vec3 st=(pos>0u)?vec3(s[a],s[a+1u],s[a+2u]):vec3(0.0);
 float xv=s[Q+c];
 float vv=dot(vec4(st,xv),wv);
 s[Q+c]=vv*sig(vv);
 s[a]=st.y; s[a+1u]=st.z; s[a+2u]=xv;
}
