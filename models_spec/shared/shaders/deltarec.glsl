// Stage 2 of split DeltaNet (decode): 128 WGs (8 V-slices/head), 100% coalesced, single read+write of S!
// Each thread holds 32 floats of S[h, r, vcol] in 8 named vec4 VGPRs (zero scratch, ~48 VGPRs!).
shared float sq[128], sk[128];

void main(){
 uint h=gx>>3u, vs=gx&7u;
 uint heads=p[1], o=p[0], channels=p[4], width=heads*128u;
 uint cq=Q+128u*h+lid, ck=cq+2048u;
 vec2 va=vec2(s[cq],s[cq+64u]), vb=vec2(s[ck],s[ck+64u]);
 va*=inversesqrt(subgroupAdd(dot(va,va))+1e-6)*0.0883883476483;
 vb*=inversesqrt(subgroupAdd(dot(vb,vb))+1e-6);
 sq[lid]=va.x; sq[lid+64u]=va.y; sk[lid]=vb.x; sk[lid+64u]=vb.y;
 barrier();

 uint zoff=Q+channels, boff=zoff+width, aoff=boff+heads;
 float t0=s[aoff+h]+wf(o+heads+h);
 float decay=exp(-exp(wf(o+h))*(max(t0,0.0)+log(1.0+exp(-abs(t0)))));
 float beta=sig(s[boff+h]);

 uint vc=lid&15u, kr=lid>>4u;
 uint vcol=vs*16u+vc;
 uint rb=kr*32u;
 uint sb=p[2]+h*16384u+rb*128u+vcol;

 vec4 s0=vec4(0.0),s1=vec4(0.0),s2=vec4(0.0),s3=vec4(0.0);
 vec4 s4=vec4(0.0),s5=vec4(0.0),s6=vec4(0.0),s7=vec4(0.0);
#define LOAD4(sv,k) sv=vec4(s[sb+(k)*128u],s[sb+(k+1u)*128u],s[sb+(k+2u)*128u],s[sb+(k+3u)*128u])
#define STORE4(sv,k) { s[sb+(k)*128u]=sv.x; s[sb+(k+1u)*128u]=sv.y; s[sb+(k+2u)*128u]=sv.z; s[sb+(k+3u)*128u]=sv.w; }
#define K4(k) vec4(sk[rb+(k)],sk[rb+(k)+1u],sk[rb+(k)+2u],sk[rb+(k)+3u])
#define Q4(k) vec4(sq[rb+(k)],sq[rb+(k)+1u],sq[rb+(k)+2u],sq[rb+(k)+3u])

 float mem=0.0;
 if(pos>0u){
  LOAD4(s0,0u);  LOAD4(s1,4u);  LOAD4(s2,8u);  LOAD4(s3,12u);
  LOAD4(s4,16u); LOAD4(s5,20u); LOAD4(s6,24u); LOAD4(s7,28u);
  mem=dot(s0,K4(0u))+dot(s1,K4(4u))+dot(s2,K4(8u))+dot(s3,K4(12u))
     +dot(s4,K4(16u))+dot(s5,K4(20u))+dot(s6,K4(24u))+dot(s7,K4(28u));
 }
 mem+=subgroupShuffleXor(mem,16u);
 mem+=subgroupShuffleXor(mem,32u);
 float vv=s[Q+4096u+128u*h+vcol];
 float dv=(vv-mem*decay)*beta;

 float y=0.0;
#define UPD4(sv,k) { sv=sv*decay+K4(k)*dv; STORE4(sv,k); y+=dot(sv,Q4(k)); }
 UPD4(s0,0u)  UPD4(s1,4u)  UPD4(s2,8u)  UPD4(s3,12u)
 UPD4(s4,16u) UPD4(s5,20u) UPD4(s6,24u) UPD4(s7,28u)

 y+=subgroupShuffleXor(y,16u);
 y+=subgroupShuffleXor(y,32u);
 if(kr==0u) s[ATT+128u*h+vcol]=y;
}
