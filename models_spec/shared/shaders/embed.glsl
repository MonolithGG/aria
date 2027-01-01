void main(){
 uint token=t[16+pos];
 if(token>=p[2] && token<p[2]+p[3]) s[id]=bf(p[0],(token-p[2])*p[1]+id)*uintBitsToFloat(p[4]);
}
