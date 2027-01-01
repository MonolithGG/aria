void main(){
 uint a=p[0]+4*id,c=p[1]+3*id;
 vec3 old=pos==0?vec3(0):vec3(s[c],s[c+1],s[c+2]);
 float x=s[Q+id];
 float v=dot(vec4(old,x),vec4(wf(a),wf(a+1),wf(a+2),wf(a+3)));
 s[Q+id]=v*sig(v);
 s[c]=old.y;s[c+1]=old.z;s[c+2]=x;
}
