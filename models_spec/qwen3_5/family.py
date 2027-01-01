"""Qwen3.5 dense and sparse text towers."""
import numpy as np
from ..shared.graph import H,N,T,Q,ATT,F,U,Z,B,A,ROUTE,EXPERT,BANK,fp

# hidden, FFN (per expert for MoE), layers, Q, KV, head size, linear V heads, experts, top k
SHAPES={
    '0.8B':(1024,3584,24,8,2,256,16,0,0),
    '2B':(2048,6144,24,8,2,256,16,0,0),
    '4B':(2560,9216,32,16,4,256,32,0,0),
    '9B':(4096,12288,32,16,4,256,32,0,0),
    '27B':(5120,17408,64,24,4,256,48,0,0),
    '35B-A3B':(2048,512,40,16,2,256,32,256,8),
    '122B-A10B':(3072,1024,48,32,2,256,64,256,8),
    '397B-A17B':(4096,1024,60,32,2,256,64,512,10),
}

def linear_attention(g,k):
    heads=g.c['linear_num_value_heads']
    width=heads*128
    channels=4096+width
    d=g.d
    read=g.source.read
    qkv=read(k+'in_proj_qkv.weight',channels,d)
    z=read(k+'in_proj_z.weight',width,d)
    b=read(k+'in_proj_b.weight',heads,d)
    a=read(k+'in_proj_a.weight',heads,d)
    conv_w=fp(read(k+'conv1d.weight',channels,1,4))
    a_log=fp(read(k+'A_log',heads))
    dt_bias=fp(read(k+'dt_bias',heads))
    g_norm=fp(read(k+'norm.weight',128))
    if heads==16:
        # Contiguous [qkv, z, b, a] layout in Q, as in the dedicated v1 engine.
        if g.sizing:
            combined=np.broadcast_to(np.uint16(0),(channels+width+2*heads,d))
        else:
            combined=np.concatenate([np.asarray(qkv),np.asarray(z),np.asarray(b),np.asarray(a)],axis=0)
        g.matrix(combined,N,Q,None)
        # Fused conv1d + SiLU + L2Norm + Gated Delta + gated RMSNorm (validated shape).
        conv_state=g.state
        s_state=g.state+3*channels
        g.weights('delta',heads,[a_log,dt_bias,g_norm,conv_w],heads,s_state,conv_state,channels,1,1)
        g.state+=3*channels+heads*128*128
    else:
        g.matrix_split([qkv,z,a,b],[Q,Z,A,B],N)
        g.weights('conv',channels//64,[conv_w],g.state)
        g.state+=3*channels
        g.weights('delta',heads,[a_log,dt_bias,g_norm],heads,g.state)
        g.state+=heads*128*128
    g.linear(k+'out_proj',g.d,width,ATT,T)

def experts(g,k):
    c=g.c
    width,n,top=c['moe_intermediate_size'],c['num_experts'],c['num_experts_per_tok']
    d=g.d
    g.linear(k+'gate',n,d,N,ROUTE,16)
    g.linear(k+'shared_expert_gate',1,d,N,ROUTE+n,16)
    g.op('route',1,n,top)
    g.dense(k+'shared_expert.',c['shared_expert_intermediate_size'],T)
    # Store groups of experts in contiguous banks. Only selected rows perform dot products.
    prefix=k+'experts.'
    count=max(1,BANK//(d*width*4))
    def group(name,rows,cols,first,last):
        key=prefix+name
        if g.source.prefix+key+'.weight' in g.source.index: key+='.weight'
        if g.source.prefix+key in g.source.index:
            return g.source.read(key,n,rows,cols)[first:last]
        if name!='down_proj':
            fused=prefix+'gate_up_proj'
            if g.source.prefix+fused in g.source.index:
                offset=0 if name=='gate_proj' else rows
                return g.source.read(fused,n,2*rows,cols)[first:last,offset:offset+rows,:]
        return np.stack([g.source.read(prefix+str(i)+'.'+name+'.weight',rows,cols) for i in range(first,last)])
    for first in range(0,n,count):
        for name,dst in [('gate_proj',F),('up_proj',U)]:
            x=group(name,width,d,first,min(n,first+count))
            g.matrix(x,N,dst,expert=(first,top,0,width))
    g.op('activate',width*top//64,F,U,1)
    for first in range(0,n,count):
        x=group('down_proj',d,width,first,min(n,first+count))
        g.matrix(x,F,EXPERT,expert=(first,top,width,d))
    g.op('mix',d//64,d,top,n)

def layer(g,i):
    k=f'layers.{i}.'
    n=g.c['num_hidden_layers']
    if i%4==3: g.attention(k+'self_attn.')
    else: linear_attention(g,k+'linear_attn.')
    g.norm_add(k+'post_attention_layernorm',T,H,N)
    if g.c.get('num_experts'): experts(g,k+'mlp.')
    else: g.dense(k+'mlp.',g.c['intermediate_size'],T)
    if i+1<n:
        g.norm_add(f'layers.{i+1}.input_layernorm',T,H,N)
    else:
        g.norm_add('norm',T,H,N)
        g.final_norm_done=True
layer.fused_input_norm='layers.0.input_layernorm'
