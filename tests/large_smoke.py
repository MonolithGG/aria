"""Materialize full synthetic Q4 graph sizes with a single nonzero token.
This exercises buffer boundaries and GPU dispatch, not model quality or speed.
"""
from pathlib import Path
import shutil,sys,subprocess,tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models_spec import ROOT, ENGINE
from models_spec.profiles import configurations,plan
from models_spec.shared.graph import OPS

def smoke(arch):
    name,c,_,module=next(x for x in configurations() if x[0]=='4B' and x[2]==arch)
    g=plan(c,'q4',4096,arch,module)
    end=2048+sum(g.banks)
    if end+2**31>shutil.disk_usage(ROOT).free: raise OSError('Insufficient temporary space')
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as td:
        path=Path(td)/'smoke.aria'
        with path.open('wb') as f:
            f.seek(end)
            np.asarray(g.banks,dtype='<u4').tofile(f)
            np.asarray(g.ops,dtype='<u4').tofile(f)
            length=f.tell()
            h=np.zeros(512,dtype='<u4')
            h[0]=4
            h[6]=0x41495241
            h[10]=arch
            h[12:14]=[2,4096]
            h[16:28]=[g.d,g.v,c['num_hidden_layers'],g.state,len(g.banks),len(g.ops),
                      g.prefill,end&0xffffffff,end>>32,length&0xffffffff,length>>32,0]
            f.seek(0)
            h.tofile(f)
            # Every projection has zero scale except the head's token 42.
            for op,bank,count,*p in g.ops:
                base=2048+sum(g.banks[:bank])
                if OPS[op]=='norm':
                    # The graph stores RMS scale after adding the residual unit offset.
                    # Chained Gemma norms keep two consecutive weight vectors.
                    f.seek(base+4*p[0])
                    np.ones(p[1]*(2 if p[5]==2 else 1),dtype='<f4').tofile(f)
                if OPS[op]=='embednorm':
                    f.seek(base+4*p[1])
                    np.ones(p[2],dtype='<f4').tofile(f)
                    if p[3]==0:
                        f.seek(base+4*p[0]+42*p[2]*2)
                        f.write(bytes([128,63]))
                if OPS[op]=='embed' and p[2]==0:
                    f.seek(base+4*p[0]+42*g.d*2)
                    f.write(bytes([128,63]))
                if OPS[op]=='mv4' and p[4]==524288:
                    f.seek(base+4*p[0]+42*g.d//2)
                    f.write(bytes([15]))
                    f.seek(base+4*p[1]+4*42)
                    f.write(bytes([0,0,128,63]))
        result=subprocess.run([ENGINE,path,'8','1','4096'],
                              cwd=ROOT,text=True,capture_output=True,input='9 0 - 42 42 42\nEXIT\n')
        tokens=[int(i) for line in result.stdout.splitlines() if line.startswith('TOK ') for i in line.split()[1:]]
        assert not result.returncode and tokens==[42]*9,(result.stderr,result.stdout)
        print(module.__name__,name,'synthetic Q4, 4096 context, PASS',flush=True)
if __name__=='__main__':
    for arch in [0,1]:smoke(arch)
