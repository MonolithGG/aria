"""Gemma 3 text towers. Shape tuple = hidden, FFN, layers, Q heads, KV heads, head size."""
from ..shared.graph import H,N,T

SHAPES={
    '270M':(640,2048,18,4,1,256),
    '1B':(1152,6912,26,4,1,256),
    '4B':(2560,10240,34,8,4,256),
    '12B':(3840,15360,48,16,8,256),
    '27B':(5376,21504,62,32,16,128),
}

def layer(g,i):
    k=f'layers.{i}.'
    n=g.c['num_hidden_layers']
    schedule=g.c.get('layer_types')
    local=schedule[i]=='sliding_attention' if schedule else i%6!=5
    g.attention(k+'self_attn.',local)
    g.norm_chain(k+'post_attention_layernorm',k+'pre_feedforward_layernorm',T,H,N)
    g.dense(k+'mlp.',g.c['intermediate_size'],T)
    if i+1<n:
        g.norm_chain(k+'post_feedforward_layernorm',f'layers.{i+1}.input_layernorm',T,H,N)
    else:
        g.norm_chain(k+'post_feedforward_layernorm','norm',T,H,N)
        g.final_norm_done=True
layer.fused_input_norm='layers.0.input_layernorm'
