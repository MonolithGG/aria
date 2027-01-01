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
    g.norm(k+'input_layernorm',H,N)
    schedule=g.c.get('layer_types')
    local=schedule[i]=='sliding_attention' if schedule else i%6!=5
    g.attention(k+'self_attn.',local)
    g.norm(k+'post_attention_layernorm',T,H,1)
    g.norm(k+'pre_feedforward_layernorm',H,N)
    g.dense(k+'mlp.',g.c['intermediate_size'],T)
    g.norm(k+'post_feedforward_layernorm',T,H,1)
