// Four query heads and one shared key/value head, split-half RoPE.
void main() {
    uint h=group;
    uint i=Q+256*h+lid;
    vec4 v=vec4(s[i],s[i+64],s[i+128],s[i+192]);
    uint norm=w[base+(h==4?5:4)]+lid;
    v*=rs(dot(v,v),256);
    v*=vec4(wf(norm),wf(norm+64),wf(norm+128),wf(norm+192));
    uint table=w[globalLayer?5:4]+256*pos+lid;
    vec2 cs=vec2(wf(table),wf(table+64)),sn=vec2(wf(table+128),wf(table+192));
    vec4 rot=vec4(v.xy*cs-v.zw*sn,v.zw*cs+v.xy*sn);
    uint dst=h==4 ? kv(pos)+lid : i;
    s[dst]=rot.x; s[dst+64]=rot.y; s[dst+128]=rot.z; s[dst+192]=rot.w;
    if(h==4) put4(kv(pos)+256+4*lid,read4(Q+1280+4*lid));
}
