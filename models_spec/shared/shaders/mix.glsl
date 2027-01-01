void main(){
 float r=s[T+id];
 if(p[3]==0u)r*=sig(s[ROUTE+p[2]]);
 for(uint i=0;i<p[1];i++)r+=s[CHOICE+16+i]*s[EXPERT+i*p[0]+id];
 s[T+id]=r;
}
