void main(){
 uint id2=gx*64u+lid;
 float v=s[roff(p[0],gy)+id2];
 float gate=p[2]==1?v*sig(v):.5*v*(1.+tanh(clamp(.7978845608*v*(1.+.044715*v*v),-10.,10.)));
 s[roff(p[0],gy)+id2]=gate*s[roff(p[1],gy)+id2];
}
