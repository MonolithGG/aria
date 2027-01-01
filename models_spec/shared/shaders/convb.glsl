void main(){
 uint id2=gx*64u+lid;
 uint a=p[0]+4u*id2,c=p[1]+3u*id2;
 for(uint j=0;j<8;j++){
  uint ppos=POSB+j;
  vec3 old=ppos==0?vec3(0):vec3(s[c],s[c+1],s[c+2]);
  float x=s[roff(Q,j)+id2];
  vec4 wv=vec4(wf(a),wf(a+1),wf(a+2),wf(a+3));
  float v=dot(vec4(old,x),wv);
  s[roff(Q,j)+id2]=v*sig(v);
  s[c]=old.y;s[c+1]=old.z;s[c+2]=x;
 }
}
