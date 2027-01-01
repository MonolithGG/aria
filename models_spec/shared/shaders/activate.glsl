void main(){
 float v=s[p[0]+id];
 float gate=p[2]==1?v*sig(v):.5*v*(1.+tanh(clamp(.7978845608*v*(1.+.044715*v*v),-10.,10.)));
 s[p[0]+id]=gate*s[p[1]+id];
}
