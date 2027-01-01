// Fused Causal Conv1D + SiLU + L2Norm + Gated Delta Rule + Qwen3_5RMSNormGated.
// Eliminates 18 separate conv1d dispatches, 18 full GPU barriers, and Q buffer roundtrips.
shared float sq[128];
shared float sk[128];
void main() {
    uint head=group;
    uint S_base=cache+18432u+head*16384u;
    float a_neg_exp=-exp(wf(w[base+4u]+head));
    float dt_b=wf(w[base+5u]+head);
    float nw0=wf(w[base+6u]+lid);
    float nw1=wf(w[base+6u]+lid+64u);

    // Preload depthwise conv1d weights & states for this thread's 6 channels (q0,q1,k0,k1,v0,v1).
    uint cq0=head*128u+lid, cq1=cq0+64u;
    uint ck0=2048u+cq0, ck1=ck0+64u;
    uint cv0=4096u+cq0, cv1=cv0+64u;
    uint cw_base=w[base+3u];
    vec4 wq0=weight4(cw_base+cq0*4u), wq1=weight4(cw_base+cq1*4u);
    vec4 wk0=weight4(cw_base+ck0*4u), wk1=weight4(cw_base+ck1*4u);
    vec4 wv0=weight4(cw_base+cv0*4u), wv1=weight4(cw_base+cv1*4u);

    vec3 sq0=vec3(0.0),sq1=vec3(0.0),sk0=vec3(0.0),sk1=vec3(0.0),sv0=vec3(0.0),sv1=vec3(0.0);
    if(t[0]>0u) {
        uint o;
        o=cache+cq0*3u; sq0=vec3(s[o],s[o+1u],s[o+2u]);
        o=cache+cq1*3u; sq1=vec3(s[o],s[o+1u],s[o+2u]);
        o=cache+ck0*3u; sk0=vec3(s[o],s[o+1u],s[o+2u]);
        o=cache+ck1*3u; sk1=vec3(s[o],s[o+1u],s[o+2u]);
        o=cache+cv0*3u; sv0=vec3(s[o],s[o+1u],s[o+2u]);
        o=cache+cv1*3u; sv1=vec3(s[o],s[o+1u],s[o+2u]);
    }

    for(uint s_idx=0u;s_idx<param;s_idx++) {
        uint cur_pos=t[0]+s_idx;
        uint slice=s_idx*STEP;

        // Causal Conv1D + SiLU in registers
        float xq0=s[slice+Q+cq0], xq1=s[slice+Q+cq1];
        float xk0=s[slice+Q+ck0], xk1=s[slice+Q+ck1];
        float xv0=s[slice+Q+cv0], xv1=s[slice+Q+cv1];

        float q0=dot(wq0.xyz,sq0)+wq0.w*xq0; q0=q0/(1.0+exp(-q0)); sq0=vec3(sq0.yz,xq0);
        float q1=dot(wq1.xyz,sq1)+wq1.w*xq1; q1=q1/(1.0+exp(-q1)); sq1=vec3(sq1.yz,xq1);
        float k0=dot(wk0.xyz,sk0)+wk0.w*xk0; k0=k0/(1.0+exp(-k0)); sk0=vec3(sk0.yz,xk0);
        float k1=dot(wk1.xyz,sk1)+wk1.w*xk1; k1=k1/(1.0+exp(-k1)); sk1=vec3(sk1.yz,xk1);
        float val0=dot(wv0.xyz,sv0)+wv0.w*xv0; val0=val0/(1.0+exp(-val0)); sv0=vec3(sv0.yz,xv0);
        float val1=dot(wv1.xyz,sv1)+wv1.w*xv1; val1=val1/(1.0+exp(-val1)); sv1=vec3(sv1.yz,xv1);

        float inv_q=inversesqrt(subgroupAdd(q0*q0+q1*q1)+1e-6)*0.08838834764831845;
        float inv_k=inversesqrt(subgroupAdd(k0*k0+k1*k1)+1e-6);
        sq[lid]=q0*inv_q;
        sq[lid+64u]=q1*inv_q;
        sk[lid]=k0*inv_k;
        sk[lid+64u]=k1*inv_k;
        barrier();

        float b_val=s[slice+Q+8192u+head];
        float a_val=s[slice+Q+8208u+head];
        float beta=1.0/(1.0+exp(-b_val));
        float sp_in=a_val+dt_b;
        float softplus=(sp_in>20.0)?sp_in:log(1.0+exp(sp_in));
        float decay=exp(a_neg_exp*softplus);

        float o0=0.0,o1=0.0;
        if(cur_pos==0u) {
            float d0=val0*beta, d1=val1*beta;
            for(uint k=0u;k<128u;k++) {
                uint off=S_base+k*128u+lid;
                float s0=sk[k]*d0, s1=sk[k]*d1;
                s[off]=s0; s[off+64u]=s1;
                o0+=s0*sq[k]; o1+=s1*sq[k];
            }
        } else {
            float kv0=0.0, kv1=0.0;
            for(uint k=0u;k<128u;k+=4u) {
                uint o_a=S_base+k*128u+lid;
                uint o_b=o_a+128u, o_c=o_a+256u, o_d=o_a+384u;
                float ka=sk[k], kb=sk[k+1u], kc=sk[k+2u], kd=sk[k+3u];
                kv0+=s[o_a]*ka+s[o_b]*kb+s[o_c]*kc+s[o_d]*kd;
                kv1+=s[o_a+64u]*ka+s[o_b+64u]*kb+s[o_c+64u]*kc+s[o_d+64u]*kd;
            }
            float d0=(val0-kv0*decay)*beta;
            float d1=(val1-kv1*decay)*beta;
            for(uint k=0u;k<128u;k+=4u) {
                uint o_a=S_base+k*128u+lid;
                uint o_b=o_a+128u, o_c=o_a+256u, o_d=o_a+384u;
                float ka=sk[k], kb=sk[k+1u], kc=sk[k+2u], kd=sk[k+3u];
                float qa=sq[k], qb=sq[k+1u], qc=sq[k+2u], qd=sq[k+3u];
                float s0a=s[o_a]*decay+ka*d0, s0b=s[o_b]*decay+kb*d0, s0c=s[o_c]*decay+kc*d0, s0d=s[o_d]*decay+kd*d0;
                float s1a=s[o_a+64u]*decay+ka*d1, s1b=s[o_b+64u]*decay+kb*d1, s1c=s[o_c+64u]*decay+kc*d1, s1d=s[o_d+64u]*decay+kd*d1;
                s[o_a]=s0a; s[o_b]=s0b; s[o_c]=s0c; s[o_d]=s0d;
                s[o_a+64u]=s1a; s[o_b+64u]=s1b; s[o_c+64u]=s1c; s[o_d+64u]=s1d;
                o0+=s0a*qa+s0b*qb+s0c*qc+s0d*qd;
                o1+=s1a*qa+s1b*qb+s1c*qc+s1d*qd;
            }
        }
        float inv_o=inversesqrt(subgroupAdd(o0*o0+o1*o1)*(1.0/128.0)+1e-6);
        float z0=s[slice+Q+6144u+head*128u+lid];
        float z1=s[slice+Q+6144u+head*128u+lid+64u];
        s[slice+ATT+head*128u+lid]=(o0*inv_o)*nw0*(z0/(1.0+exp(-z0)));
        s[slice+ATT+head*128u+lid+64u]=(o1*inv_o)*nw1*(z1/(1.0+exp(-z1)));
        barrier();
    }

    // Write updated conv1d states once after chunk
    uint o;
    o=cache+cq0*3u; s[o]=sq0.x; s[o+1u]=sq0.y; s[o+2u]=sq0.z;
    o=cache+cq1*3u; s[o]=sq1.x; s[o+1u]=sq1.y; s[o+2u]=sq1.z;
    o=cache+ck0*3u; s[o]=sk0.x; s[o+1u]=sk0.y; s[o+2u]=sk0.z;
    o=cache+ck1*3u; s[o]=sk1.x; s[o+1u]=sk1.y; s[o+2u]=sk1.z;
    o=cache+cv0*3u; s[o]=sv0.x; s[o+1u]=sv0.y; s[o+2u]=sv0.z;
    o=cache+cv1*3u; s[o]=sv1.x; s[o+1u]=sv1.y; s[o+2u]=sv1.z;
}
