void main(){
 uint token=uint(s[MAXIMA+group*2+1]);
 if(token<p[2] || token>=p[2]+p[3])return;
 uint start=(token-p[2])*p[1];
 float sum=0.;
 for(uint i=lid;i<p[1];i+=64)sum+=bf(p[0],start+i)*s[N+i];
 sum=subgroupAdd(sum);
 if(lid==0)s[MAXIMA+group*2]=sum;
}
