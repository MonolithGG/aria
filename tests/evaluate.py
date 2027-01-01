"""Measure full greedy continuations and compare the independent reference logits."""
from pathlib import Path
import csv,json,statistics,sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aria import Aria,ROOT
import numpy as np
os.chdir(ROOT)
(ROOT/'reports').mkdir(exist_ok=True)
folder=ROOT/'output'
MODES=['bf16','q8','mixed','fast','q4']
def report(name):
    return 'reports/aria-'+name+'.csv'
def validate():
    test=json.loads((folder/'reference.json').read_text())
    assert len(test)==5
    with open(report('correctness'),'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','case','input','n','first_match','prefix_match','same_position','max_abs','mean_abs','cosine','finite','generated'])
        for mode in MODES:
            with Aria(mode=mode) as engine:
                for i,case in enumerate(test):
                    assert engine.tokenizer.encode(case['prompt']).ids==case['ids']
                    expect=case['generated']
                    r=engine.generate(case['prompt'],len(expect),False,'output/test.bin')
                    a=np.fromfile(folder/f'ref-{i}.bin','f4').astype('f8')
                    b=np.fromfile(folder/'test.bin','f4').astype('f8')
                    assert len(a)==len(b)==262144 and np.isfinite(b).all()
                    error=abs(a-b)
                    cosine=(a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
                    same=[x==y for x,y in zip(r['ids'],expect)]
                    common=same.index(False) if False in same else len(same)
                    writer.writerow([mode,i,r['prompt'],len(same),same[0],common,sum(same),error.max(),error.mean(),cosine,True,' '.join(map(str,r['ids']))])
                    print(mode,i,r['prompt'],common,len(expect),'LInf',round(error.max(),6),'cos',round(cosine,6),flush=True)
                    f.flush()
                    if mode=='bf16':
                        assert all(same) and error.max()<0.005
def performance():
    with open(report('performance'),'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['device','mode','prompt','generated','repeats','first_ms','prefill_tps','median_tps','p10_tps','p90_tps','total_tps','load_s','settings'])
        for mode in MODES:
            with Aria(mode=mode) as engine:
                for prompt in ['The capital of France is','A cidade de São Paulo é','Once upon a time, there was a young scientist who loved the stars. '*8]:
                    ids=engine.tokenizer.encode(prompt).ids
                    engine.generate(ids,17,False)
                    n=129
                    runs=7 if len(ids)<64 else 5
                    times=[]; rows=[]
                    for _ in range(runs):
                        start=time.perf_counter()
                        rows.append(engine.generate(ids,n,False))
                        times.append(time.perf_counter()-start)
                    assert all(r['ids']==rows[0]['ids'] for r in rows)
                    speed=[r['decode_tps'] for r in rows]
                    first=statistics.median(r['first_ms'] for r in rows)
                    w.writerow([engine.device,mode,len(ids),n,runs,first,len(ids)*1000/first,statistics.median(speed),
                                 *np.percentile(speed,[10,90]),n/statistics.median(times),engine.load_time,' '.join(map(str,engine.params))])
                    print(mode,len(ids),'first',round(first,2),'decode',round(statistics.median(speed),2),'total',round(n/statistics.median(times),2),flush=True)
                    f.flush()
if __name__=='__main__':
    if '--bench-only' not in sys.argv: validate()
    if '--check-only' not in sys.argv: performance()
