"""Offline structural checks, no GPU throughput claims."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models_spec.profiles import configurations,plan
from models_spec.shared.graph import BANK,OPS

def test_layouts():
    for name,c,arch,module in configurations():
        for mode in ('q4','mixed','q8','bf16'):
            graph=plan(c,mode,4096,arch,module)
            assert 0<len(graph.ops)<=100000 and 0<len(graph.banks)<=8192
            assert all(0<b<=BANK and b%4==0 for b in graph.banks)
            for op,bank,n,*args in graph.ops:
                assert 0<=bank<len(graph.banks) and len(args)==16
                while n>65535 and n%2==0:n//=2
                assert 0<n<=65535,(name,OPS[op],n)
            kinds=[OPS[r[0]] for r in graph.ops]
            expected_att = c['num_hidden_layers']//4 if arch==1 else c['num_hidden_layers']
            expected_route = (c['num_recurrent_layers']*c['default_num_loops']) if arch==2 else (c['num_hidden_layers'] if c.get('num_experts') else 0)
            assert kinds.count('attention')==expected_att
            assert kinds.count('route')==expected_route
            if mode=='q4':
                print(module.__name__,name,'Q4 / 4096 minimum GiB',round((sum(graph.banks)+4*graph.state)/2**30,2))
    print('PASS',len(list(configurations())),'profiles x 4 precisions')

if __name__=='__main__':test_layouts()
