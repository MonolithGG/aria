// Stage 3 of split DeltaNet (prefill-8): per-head RMSNorm * g_norm * SiLU(z) in-place on ATT (gx=16, gy=8).
void main(){
 uint h=gx, heads=p[1], o=p[0], channels=p[4], idx=128u*h+lid;
 uint attBase=roff(ATT,gy);
 vec2 y=vec2(s[attBase+idx],s[attBase+idx+64u]);
 y*=inversesqrt(subgroupAdd(dot(y,y))/128.0+1e-6);
 uint zoff=roff(Q,gy)+channels;
 vec2 z=vec2(s[zoff+idx],s[zoff+idx+64u]);
 uint n=o+2u*heads+lid;
 y*=vec2(wf(n),wf(n+64u))*z/(1.0+exp(-z));
 s[attBase+idx]=y.x; s[attBase+idx+64u]=y.y;
}
