"""Resolve text checkpoints by shape. Never select an engine by repository name alone."""
import json
from .gemma3 import family as gemma
from .qwen3_5 import family as qwen
from .pascal import family as pascal

def profile(folder,arch):
    raw=json.loads((folder/'config.json').read_text(encoding='utf8'))
    if arch==2:
        c=pascal.normalize_config(raw)
        shape=(c['hidden_size'],c['intermediate_size'],c['num_hidden_layers'],
               c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'],0,
               c['num_experts'],c['num_experts_per_tok'])
        name=next((n for n,dims in pascal.SHAPES.items() if shape==dims),None)
        if not name: raise ValueError(f'Unsupported text tower {shape}')
        return pascal,name,c
    c=raw.get('text_config',raw).copy()
    c.setdefault('tie_word_embeddings',raw.get('tie_word_embeddings',True))
    module=qwen if arch else gemma
    shape=(c['hidden_size'],c.get('intermediate_size') or c.get('moe_intermediate_size'),
           c['num_hidden_layers'],c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'])
    if arch:
        shape+=c['linear_num_value_heads'],c.get('num_experts',0),c.get('num_experts_per_tok',0)
        for key,value in dict(linear_num_key_heads=16,linear_key_head_dim=128,
                              linear_value_head_dim=128,linear_conv_kernel_dim=4,vocab_size=248320).items():
            if c[key]!=value: raise ValueError(f'Unsupported {key}')
        expected=['linear_attention']*3+['full_attention']
        if c.get('layer_types',expected*(shape[2]//4)) != expected*(shape[2]//4):
            raise ValueError('Unexpected Qwen full attention schedule')
        if shape[-2] and c.get('shared_expert_intermediate_size')!=shape[1]:
            raise ValueError('Unsupported shared expert shape')
    else:
        if c.get('layer_types') and (len(c['layer_types'])!=shape[2] or
                any(x not in ('full_attention','sliding_attention') for x in c['layer_types'])):
            raise ValueError('Invalid Gemma attention schedule')
        if c['vocab_size'] not in (262144,262208) or c.get('hidden_activation','gelu_pytorch_tanh')!='gelu_pytorch_tanh':
            raise ValueError('Unsupported Gemma activation or vocabulary')
    name=next((n for n,dims in module.SHAPES.items() if shape==dims),None)
    if not name: raise ValueError(f'Unsupported text tower {shape}')
    if c.get('rms_norm_eps',1e-6)!=1e-6 or c.get('attention_bias',False):
        raise ValueError('Unsupported normalization or attention bias')
    return module,name,c

def write_graph(src,dst,c,mode,cap,arch,module):
    from .shared.graph import Source,Graph
    from shutil import disk_usage
    graph=plan(c,mode,cap,arch,module)
    required=sum(graph.banks)+2048+len(graph.ops)*76+len(graph.banks)*4
    print(f'Weights {required/2**30:.2f} GiB | minimum VRAM {(required+graph.state*4)/2**30:.2f} GiB | {len(graph.ops)} dispatch records',flush=True)
    if disk_usage(dst.parent).free<required+128*1024**2:
        raise OSError('Not enough space for output weights and tokenizer')
    with dst.open('wb') as out:
        graph=Graph(out,Source(src),c,cap,mode,arch)
        graph.compile(module.layer)

def plan(c,mode,cap,arch,module):
    """Construct the real dispatch layout with zero-stride views, without reading any weights."""
    from io import BytesIO
    import numpy as np
    from .shared.graph import Graph
    class Shapes:
        prefix=''
        index={'lm_head.weight'} | {f'layers.{i}.mlp.experts.{k}' for i in range(c['num_hidden_layers'])
                                   for k in ('gate_up_proj','down_proj')}
        def read(self,name,*shape,**kwargs):
            return np.broadcast_to(np.uint16(0),shape)
    graph=Graph(BytesIO(),Shapes(),c,cap,mode,arch)
    graph.sizing=True
    graph.compile(module.layer)
    return graph

def configurations():
    yield 'mini',pascal.default_config(),2,pascal
    for arch,module in enumerate((gemma,qwen)):
        for name,dims in module.SHAPES.items():
            d,m,l,h,k,hd=dims[:6]
            c=dict(hidden_size=d,intermediate_size=m,num_hidden_layers=l,
                   num_attention_heads=h,num_key_value_heads=k,head_dim=hd,
                   vocab_size=248320 if arch else (262144 if d<=1152 else 262208),
                   tie_word_embeddings=not arch or name in ('0.8B','2B','4B'))
            if arch:
                c.update(linear_num_value_heads=dims[6],num_experts=dims[7],num_experts_per_tok=dims[8],
                         moe_intermediate_size=m,shared_expert_intermediate_size=m)
            else:
                c.update(sliding_window=512 if d<=1152 else 1024,query_pre_attn_scalar=168 if hd==128 else 256)
            yield name,c,arch,module


def catalog(args):
    import argparse
    parser=argparse.ArgumentParser(prog='python aria.py profiles',description='Estimate GPU storage without weights')
    parser.add_argument('-q','--mode',choices=['bf16','mixed','q4','q8'],default='q4')
    parser.add_argument('-c','--context',type=int,default=4096)
    options=parser.parse_args(args)
    if not 1<=options.context<=32768:
        parser.error('Expected 1..32768 positions')
    print(f'Banked text plans | {options.mode.upper()} | context {options.context} | estimates exclude driver overhead')
    print('Family      Model        Layers   Experts  Min VRAM   Real weights tested')
    for name,c,arch,module in configurations():
        label='Pascal' if arch==2 else ('Qwen3.5' if arch else 'Gemma 3')
        tested='yes, optimized' if name in ('2B','270M','mini') else 'no'
        try:
            if arch==1 and options.context>16384: raise ValueError('context')
            graph=plan(c,options.mode,options.context,arch,module)
            vram=(sum(graph.banks)+4*(graph.state+options.context+17))/2**30
            size=f'{vram:.2f} GiB'
        except ValueError:
            size='reduce ctx'
        print(f"{label:11} {name:12} {c['num_hidden_layers']:5d} {c.get('num_experts',0):9d}  {size:11} {tested}")
