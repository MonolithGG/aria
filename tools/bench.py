import sys,csv,statistics,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aria import Aria,ROOT
from models_spec.gemma3 import default_params
def run(grid,dest,iterations,count):
    prompt='The capital of France is'
    with (ROOT/'reports'/dest).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','qkv','out','gate','down','vocab','splits','batch','load_s','first_ms','median_tps','low_tps','high_tps','samples','generated','first_ids'])
        for mode,params in grid:
            with Aria(mode=mode,params=params) as engine:
                warm=engine.generate(prompt,9,stop=False)
                rows=[engine.generate(prompt,count,stop=False) for _ in range(iterations)]
                speeds=[r['decode_tps'] for r in rows]
                assert all(r['ids']==rows[0]['ids'] for r in rows)
                row=[mode,*params,engine.load_time,statistics.median(r['first_ms'] for r in rows),statistics.median(speeds),min(speeds),max(speeds),iterations,count,' '.join(map(str,rows[0]['ids'][:12]))]
                w.writerow(row);f.flush()
                print(mode,params,round(row[10],2),row[-1],flush=True)
if __name__=='__main__':
    grid=[(m,default_params(m)) for m in ['bf16','q8','mixed','q4']]
    grid+=[('q8',[l,l,l,l,v,16,4]) for l,v in [(64,64),(32,32),(16,16),(8,4)]]
    run(grid,'aria-initial.csv',3,25)
