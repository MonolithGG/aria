"""Compile local safetensors to banked Duna dispatch plans. All offsets are 32-bit words."""
import json
import struct
from pathlib import Path
import numpy as np

# Scratch regions shared with shaders/common.glsl. KV and recurrent state follow them.
H,N,T,Q,K,V,ATT,F,U,Z,B,A,ROUTE,CHOICE,EXPERT,PART,LOGITS,CACHE = (
    0,8192,16384,32768,65536,73728,81920,98304,131072,163840,172032,173056,
    174080,175104,180224,262144,524288,800000)
BANK = 512 << 20
OPS = 'embed norm add mv16 mv8 mv4 activate rope attention merge conv delta route mix advance maxima final rerank'.split()

def bits(x):
    return struct.unpack('<I',struct.pack('<f',x))[0]

class Source:
    def __init__(self,folder):
        self.index = {}
        idx=folder/'model.safetensors.index.json'
        if idx.is_file():
            names=set(json.loads(idx.read_text(encoding='utf8'))['weight_map'].values())
            if any(Path(n).name!=n or not n.endswith('.safetensors') for n in names):
                raise ValueError('Expected local safetensors shard names')
            files=[folder/n for n in names]
        else:
            files=folder.glob('*.safetensors')
        for file in sorted(files):
            raw = np.memmap(file,mode='r',dtype='u1')
            n = int.from_bytes(raw[:8],'little')
            if n > 64 << 20 or n+8 > len(raw):
                raise ValueError(f'Invalid safetensors header in {file}')
            meta=json.loads(raw[8:8+n].tobytes())
            for key, info in meta.items():
                if key=='__metadata__': continue
                if key in self.index: raise ValueError(f'Duplicate tensor {key}')
                self.index[key]=(raw,n+8,info)
        self.prefix=next((k[:-len('embed_tokens.weight')] for k in self.index
                          if k.endswith('embed_tokens.weight') and 'vision' not in k and 'mtp' not in k),None)
        if self.prefix is None: raise ValueError('Local text BF16 safetensors not found')
    def read(self,key,*shape,absolute=False):
        name = key if absolute else self.prefix+key
        raw,start,d = self.index[name]
        a,b=d['data_offsets']
        dt={'BF16':'<u2','F32':'<f4'}.get(d['dtype'])
        if not dt or d['shape']!=list(shape) or a<0 or b+start>len(raw) or b-a!=np.prod(shape)*np.dtype(dt).itemsize:
            raise ValueError(f'Expected {shape} BF16/F32 for {name}, got {d["shape"]} {d["dtype"]}')
        return raw[start+a:start+b].view(dt).reshape(shape)

def fp(x):
    return (x.astype('u4')<<16).view('f4') if x.dtype==np.uint16 else x.astype('f4',copy=False)

class Graph:
    def __init__(self,f,source,c,cap,mode,arch):
        self.f,self.source,self.c,self.cap,self.arch=f,source,c,cap,arch
        self.d,self.v=c['hidden_size'],c['vocab_size']
        self.mode=mode
        self.precision={'mixed':8,'q4':4,'bf16':16,'q8':8}[mode]
        self.ops=[]
        self.banks=[]
        self.state=CACHE
        self.sizing = False
        f.write(bytes(2048))

    def reserve(self,size):
        if size>BANK or size%4: raise ValueError(f'Bad tensor extent {size}')
        if not self.banks or self.banks[-1]+size>BANK: self.banks.append(0)
        off=self.banks[-1]//4
        self.banks[-1]+=size
        return len(self.banks)-1,off

    def op(self,name,groups,*params,bank=0):
        if len(params)>16 or groups<=0: raise ValueError(name)
        self.ops.append((OPS.index(name),bank,groups,*params,*([0]*(16-len(params)))))

    def weights(self,name,groups,arrays,*params):
        data=np.concatenate([np.ravel(a) for a in arrays]).astype('<f4')
        bank,off=self.reserve(data.nbytes)
        if not self.sizing: data.tofile(self.f)
        self.op(name,groups,off,*params,bank=bank)

    def matrix(self,x,src,dst,prec=None,expert=None):
        # Per-row Q8, 64-column Q4 scales. Split large heads by row.
        b=prec or self.precision
        width=x.shape[-1]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        stride=width*b//8
        scales={4:width//64,8:1,16:0}[b]
        rowbytes=stride+scales*4
        rows=x.shape[-2]
        limit=BANK//rowbytes
        if not expert: limit=limit//256*256
        if expert and x.shape[0]*rows>limit: raise ValueError('Expert group too large')
        records=[]
        for start in range(0,rows,limit):
            chunk=x if expert else x[start:start+limit]
            block=chunk.reshape(-1,width)
            count=len(block)
            bank,off=self.reserve(count*rowbytes)
            scale_off=off+count*stride//4
            scale_rows=[]
            for i in range(0,0 if self.sizing else count,1024):
                a=block[i:i+1024]
                if b==16:
                    if a.dtype!=np.uint16: a=(a.view('u4')>>16).astype('<u2')
                    a.tofile(self.f)
                    continue
                v=fp(a).reshape(-1,64 if b==4 else width)
                peak=np.maximum(np.abs(v).max(axis=1),1e-15)
                lim=7 if b==4 else 127
                q=(np.rint(v*(lim/peak[:,None])).clip(-lim,lim)+lim+1).astype('u1')
                if b==4:
                    q=q.reshape(-1,8)
                    q=q[:,:4] | (q[:,4:]<<4)
                q.tofile(self.f)
                scale_rows.append(peak/lim)
            if scales and not self.sizing: np.concatenate(scale_rows).astype('<f4').tofile(self.f)
            records.append((bank,off,count,start))
            if src is not None:
                if expert:
                    first,k,inp,out=expert
                    self.op('mv'+str(b),rows*k,off,scale_off,width,src,dst,rows,first,len(x),inp,out,bank=bank)
                else:
                    self.op('mv'+str(b),count,off,scale_off,width,src,dst+start,bank=bank)
        return records

    def linear(self,key,rows,cols,src,dst,prec=None):
        self.matrix(self.source.read(key+'.weight',rows,cols),src,dst,prec)

    def norm(self,key,src,dst,add=0):
        self.weights('norm',1,[fp(self.source.read(key+'.weight',self.d))+1],self.d,src,dst,add)

    def dense(self,key,width,output):
        self.linear(key+'gate_proj',width,self.d,N,F)
        self.linear(key+'up_proj',width,self.d,N,U)
        self.op('activate',width//64,F,U, self.arch)
        self.linear(key+'down_proj',self.d,width,F,output)

    def attention(self,key,local=False):
        c,d=self.c,self.d
        nh,nk,hd=c['num_attention_heads'],c['num_key_value_heads'],c['head_dim']
        q,k=nh*hd,nk*hd
        self.linear(key+'q_proj',q*(1+self.arch),d,N,Q)
        self.linear(key+'k_proj',k,d,N,K)
        self.linear(key+'v_proj',k,d,N,V)
        win=min(self.cap,c.get('sliding_window',512)) if local else self.cap
        rp=c.get('rope_parameters') or {}
        rp=rp.get('sliding_attention' if local else 'full_attention',rp)
        theta=rp.get('rope_theta',c.get('rope_local_base_freq',10000) if local else c.get('rope_theta',1e7 if self.arch else 1e6))
        scale=1 if local else (c.get('rope_scaling') or rp).get('factor',1)
        rot=64 if self.arch else hd
        inv=(float(theta)**(-np.arange(0,rot,2,dtype='f8')/rot)/scale).astype('f4')
        norms=[fp(self.source.read(key+x+'_norm.weight',hd))+1 for x in 'qk']
        self.weights('rope',nh+nk,norms+[inv],nh,nk,hd,rot,self.arch,self.state,win)
        groups=8
        self.op('attention',nh*groups,nh,nk,hd,self.arch,self.state,win,groups,bits(c.get('query_pre_attn_scalar',hd)**-.5))
        self.op('merge',nh,hd,self.arch,groups)
        self.state+=2*k*win
        self.linear(key+'o_proj',d,q,ATT,T)

    def compile(self,layer):
        d,v=self.d,self.v
        emb=self.source.read('embed_tokens.weight',v,d)
        embed=self.matrix(emb,None,None,16)
        for bank,off,count,start in embed:
            self.op('embed',d//64,off,d,start,count,bits(1 if self.arch else d**.5),bank=bank)
        for i in range(self.c['num_hidden_layers']):
            layer(self,i)
        self.prefill=len(self.ops)
        self.norm('norm',H,N)
        tied=self.c.get('tie_word_embeddings',True)
        if not tied:
            name=next(k for k in ('lm_head.weight','language_model.lm_head.weight','model.lm_head.weight') if k in self.source.index)
            emb=self.source.read(name,v,d,absolute=True)
            embed=self.matrix(emb,None,None,16)
        if self.precision==16:
            for bank,off,count,start in embed:
                self.op('mv16',count,off,0,d,N,LOGITS+start,bank=bank)
        else:
            self.matrix(emb,N,LOGITS,8 if self.mode=='q8' else 4)
        self.op('maxima',(v+255)//256,v)
        if self.precision!=16:
            for bank,off,count,start in embed:
                self.op('rerank',(v+255)//256,off,d,start,count,bank=bank)
        self.op('final',1,(v+255)//256)
        self.op('advance',1)
        if self.state>0x1fffffff: raise ValueError('KV cache exceeds 2 GiB. Reduce --context.')
        if self.sizing:
            return
        index=self.f.tell()
        np.asarray(self.banks,dtype='<u4').tofile(self.f)
        np.asarray(self.ops,dtype='<u4').tofile(self.f)
        end=self.f.tell()
        h=np.zeros(512,dtype='<u4')
        h[0]=12 if self.mode=='mixed' else self.precision
        h[6]=0x41495241
        h[10]=self.arch
        h[12:14]=[2,self.cap]
        h[16:28]=[self.d,self.v,self.c['num_hidden_layers'],self.state,len(self.banks),len(self.ops),
                  self.prefill,index&0xffffffff,index>>32,end&0xffffffff,end>>32,self.c.get('num_experts',0)]
        self.f.seek(0)
        h.tofile(self.f)
