"""Exercise the banked v2 ABI with real local weights (pack, generate, determinism, median)."""
from pathlib import Path
import sys, tempfile, struct, statistics
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aria import Aria,ROOT
from models_spec import get_spec
from models_spec.profiles import profile,write_graph
from bundle import inspect

def compare(family,mode):
    spec=get_spec(family)
    folder=spec.DEFAULT
    module,name,c=profile(folder,spec.ARCH_ID)
    cap=1024
    tok=(folder/'tokenizer.json').read_bytes()
    prompt='The capital of France is'
    dump='output/banked.bin'
    (ROOT/'output').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as temp:
        path=Path(temp)/'banked.aria'
        write_graph(folder,path,c,mode,cap,spec.ARCH_ID,module)
        with path.open('r+b') as f:
            f.seek(56)
            f.write(struct.pack('<I',len(tok)))
            f.seek(0,2)
            f.write(tok)
        print(inspect(path),flush=True)
        with Aria(path) as model:
            r=model.generate(prompt,17,False,dump)
            logits=np.fromfile(ROOT/dump,'f4')
            assert np.isfinite(logits).all(), 'non-finite logits'
            runs=[model.generate(prompt,65,False) for _ in range(3)]
            assert all(t['ids']==runs[0]['ids'] for t in runs), 'non-deterministic greedy decode'
            print(f'{family} {mode} ids={r["ids"][:8]} median={statistics.median(x["decode_tps"] for x in runs):.2f} tok/s',flush=True)

if __name__=='__main__':
    compare(*sys.argv[1:])
