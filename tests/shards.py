"""Full-size synthetic checkpoints with two local shards, zero layers and a known winning ID.

Exercise the entire conversion and runtime path, never use these fixtures for performance claims.
"""
from pathlib import Path
import io,json,struct,sys,tempfile,shutil
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aria import Aria,ROOT
from pack import pack
from models_spec.profiles import configurations
from models_spec.shared.graph import Graph
from bundle import inspect

class Schema:
    prefix='model.language_model.'
    def __init__(self):
        self.index={}
    def read(self,key,*shape,**kw):
        self.index[self.prefix+key]=shape
        return np.broadcast_to(np.uint16(0),shape)

def smoke(name):
    _,c,arch,module=next(x for x in configurations() if x[0]==name)
    c.update(rms_norm_eps=1e-6,model_type='qwen3_5_text' if arch else 'gemma3_text',
             linear_num_key_heads=16,linear_key_head_dim=128,linear_value_head_dim=128,linear_conv_kernel_dim=4)
    source=Schema()
    graph=Graph(io.BytesIO(),source,c,128,'q4',arch)
    graph.sizing=True
    graph.compile(module.layer)
    required=sum(np.prod(d)*2 for d in source.index.values())+sum(graph.banks)
    if required+2*2**30>shutil.disk_usage(ROOT).free: raise OSError('Insufficient disk for fixture')
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as td:
        folder=Path(td)
        (folder/'config.json').write_text(json.dumps(dict(model_type='qwen3_5' if arch else 'gemma3',text_config=c)))
        tokenizer=ROOT/'models'/('qwen3.5-2b' if arch else 'gemma-3-270m')/'tokenizer.json'
        weight_map={}
        for i in range(2):
            path=folder/f'shard-{i}.safetensors'
            desc={}
            off=0
            for key,shape in list(source.index.items())[i::2]:
                end=off+int(np.prod(shape))*2
                desc[key]=dict(shape=shape,dtype='BF16',data_offsets=[off,end])
                weight_map[key]=path.name
                off=end
            raw=json.dumps(desc).encode()
            raw+=b' '*(-len(raw)%8)
            with path.open('wb') as f:
                f.write(struct.pack('<Q',len(raw))+raw)
                base=f.tell()
                f.truncate(base+off)
                for key,meta in desc.items():
                    if key.endswith('embed_tokens.weight'):
                        f.seek(base+meta['data_offsets'][0]+42*c['hidden_size']*2)
                        f.write(struct.pack('<H',0x3f80))
        (folder/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=weight_map)))
        packed=pack(folder,'q4',128,folder/'test.aria',tokenizer)
        print(inspect(packed),flush=True)
        with Aria(packed) as ai:
            r=ai.generate([42]*10,17,False)
            assert r['ids']==[42]*17, r['ids']
        print('PASS',name, 'synthetic sharded checkpoint',flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['1B','0.8B']:smoke(name)
