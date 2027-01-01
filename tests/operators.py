"""Numerical GPU tests for the shapes absent from the two local checkpoints."""
from pathlib import Path
import subprocess,sys,tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models_spec import ROOT, ENGINE
from models_spec.shared.graph import Graph,H,N,T
from models_spec.qwen3_5.family import experts,linear_attention

class RandomWeights:
    prefix=''
    index={'mlp.experts.gate_up_proj','mlp.experts.down_proj'}
    def __init__(self):
        self.rng=np.random.default_rng(171)
        self.data={}
    def read(self,key,*shape,**kw):
        if key not in self.data:
            a=self.rng.normal(0,.1,shape).astype('f4')
            if 'norm' in key: a*=.2
            if key=='linear.norm.weight':a+=1
            self.data[key]=(a.view('u4')>>16).astype('<u2')
        assert self.data[key].shape==shape
        return self.data[key]
    def __getitem__(self,key):
        return (self.data[key].astype('u4')<<16).view('f4').astype('f8')

def rms(x):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
def sig(x):return 1/(1+np.exp(-x))
def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def run(kind,n):
    w=RandomWeights()
    d=128
    arch=int(kind!='gqa')
    c=dict(hidden_size=d,vocab_size=512,num_hidden_layers=1,
           moe_intermediate_size=64,shared_expert_intermediate_size=64,
           num_experts=256,num_experts_per_tok=8,linear_num_value_heads=n,
           num_attention_heads=8,num_key_value_heads=4,head_dim=n,sliding_window=3,
           query_pre_attn_scalar=168 if n==128 else 256)
    def layer(g,i):
        g.norm('input',H,N)
        if kind=='moe': experts(g,'mlp.')
        elif kind=='delta':linear_attention(g,'linear.')
        else:g.attention('attn.',True)
        g.op('add',d//64)
    ids=[2,139,77,409,33,101,4,6,38,90]
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as tmp:
        path=Path(tmp)/'test.aria'
        dest=Path(tmp)/'scores.bin'
        with path.open('wb') as f:
            Graph(f,w,c,32,'bf16',arch).compile(layer)
        subprocess.run([ENGINE,path,'32','32','32','32','32','4','1','0','32'],
                       input='1 0 '+str(dest.relative_to(ROOT))+' '+' '.join(map(str,ids))+'\nEXIT\n',
                       text=True,check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
        actual=np.fromfile(dest,'f4')
    emb=w['embed_tokens.weight']
    h=emb[ids]*(1 if arch else np.sqrt(d))
    x=rms(h)*(1+w['input.weight'])
    if kind=='moe':
        x=x[-1]
        scores=w['mlp.gate.weight']@x
        top=np.argsort(-scores)[:8]
        def ff(g,u,b):
            a=g@x
            return b@(a*sig(a)*(u@x))
        out=sig(w['mlp.shared_expert_gate.weight']@x)*ff(*[w['mlp.shared_expert.'+j+'_proj.weight'] for j in ('gate','up','down')])
        for j,v in zip(top,softmax(scores[top])):
            g,u=np.split(w['mlp.experts.gate_up_proj'][j],2)
            out+=v*ff(g,u,w['mlp.experts.down_proj'][j])
    elif kind=='delta':
        def proj(name):return x@w['linear.in_proj_'+name+'.weight'].T
        data=np.pad(proj('qkv'),((3,0),(0,0)))
        conv=w['linear.conv1d.weight'][:,0,:]
        a=sum(data[j:j+len(ids)]*conv[:,j] for j in range(4))
        q,k,v=np.split(a*sig(a),[2048,4096],axis=1)
        def norm(a):
            z=a.reshape(len(ids),16,128)
            return np.repeat(z/np.sqrt((z*z).sum(-1,keepdims=True)+1e-6),n//16,axis=1)
        q,k,v=norm(q)/np.sqrt(128),norm(k),v.reshape(len(ids),n,128)
        beta=sig(proj('b'))
        decay=np.exp(-np.exp(w['linear.A_log'])*np.logaddexp(0,proj('a')+w['linear.dt_bias']))
        mem=np.zeros((n,128,128))
        for j in range(len(ids)):
            mem*=decay[j,:,None,None]
            pred=np.einsum('nij,ni->nj',mem,k[j])
            mem+=k[j,:,:,None]*((v[j]-pred)*beta[j,:,None])[:,None,:]
        z=proj('z')[-1].reshape(n,128)
        y=rms(np.einsum('nij,ni->nj',mem,q[-1]))*w['linear.norm.weight']*z*sig(z)
        out=w['linear.out_proj.weight']@y.ravel()
    else:
        def rot(key):
            a=(x@w['attn.'+key+'_proj.weight'].T).reshape(len(ids),-1,n)
            a=rms(a)*(1+w['attn.'+key+'_norm.weight'])
            p=np.arange(len(ids))[:,None,None]*10000.**(-np.arange(0,n,2)/n)
            u,v=np.split(a,2,axis=-1)
            return np.concatenate([u*np.cos(p)-v*np.sin(p),v*np.cos(p)+u*np.sin(p)],axis=-1)
        q,k=rot('q')[-1],rot('k')[-3:].repeat(2,axis=1)
        v=(x@w['attn.v_proj.weight'].T).reshape(len(ids),4,n)[-3:].repeat(2,axis=1)
        prob=softmax(np.einsum('hd,thd->ht',q,k)/np.sqrt(c['query_pre_attn_scalar']))
        out=w['attn.o_proj.weight']@np.einsum('ht,thd->hd',prob,v).ravel()
    expected=emb@(rms(h[-1]+out)*(1+w['norm.weight']))
    err=np.max(abs(actual-expected))
    print(kind,n,'max error',err,flush=True)
    assert err<.001

if __name__=='__main__':
    for name,n in [('gqa',128),('gqa',256),('delta',32),('delta',48),('delta',64),('moe',8)]:
        run(name,n)
