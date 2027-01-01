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
OPS = ('embed norm add mv16 mv8 mv4 activate rope attention merge conv delta route mix '
       'advance maxima final rerank up16 up8 up4 split16 split8 split4 embednorm '
       'reinject moeup16 moeup8 moeup4 moedown16 moedown8 moedown4').split()

def bits(x):
    return struct.unpack('<I',struct.pack('<f',x))[0]

def lanes_for(width, rows):
    """Pick the largest row-group size that divides the width without idle lanes."""
    chunks = width // 4 if width == 640 else width // 8
    for lanes in (64, 32, 16, 8):
        if chunks % lanes == 0 and (rows * lanes) % 64 == 0:
            return lanes
    for lanes in (64, 32, 16, 8):
        if chunks % lanes == 0:
            return lanes
    return 8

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
        if self.prefix is None and 'embed.weight' in self.index: self.prefix=''
        if self.prefix is None: raise ValueError('Local text BF16/F32 safetensors not found')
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
        self.final_norm_done = False
        self.head_channels = None
        self._tables={}
        self._rope_cache={}
        self._mcache={}
        f.write(bytes(2048))

    def _shared(self,key,data_or_bytes,extra=0):
        """Store a shared FP32 table once per weight bank and return (bank, word offset)."""
        nbytes=data_or_bytes if isinstance(data_or_bytes,int) else data_or_bytes.nbytes
        cache=self._tables.setdefault(key,{})
        if not self.banks: self.banks.append(0)
        idx=len(self.banks)-1
        if idx in cache and self.banks[idx]+extra<=BANK:
            return idx,cache[idx]
        if self.banks[idx]+nbytes+extra>BANK:
            self.banks.append(0)
            idx+=1
        off=self.banks[idx]//4
        self.banks[idx]+=nbytes
        if not self.sizing and not isinstance(data_or_bytes,int):
            data_or_bytes.tofile(self.f)
        cache[idx]=off
        return idx,off

    def _rope_table(self,theta,rot):
        key=('rope',float(theta),int(rot),self.cap)
        if key in self._rope_cache: return key,self._rope_cache[key]
        if self.sizing:
            data=self.cap*rot*4
        else:
            angles=rot//2
            inv=float(theta)**(-np.arange(0,rot,2,dtype='f8')/rot)
            ang=np.arange(self.cap,dtype='f8')[:,None]*inv[None,:]
            data=np.concatenate([np.cos(ang),np.sin(ang)],axis=1).astype('<f4')
        self._rope_cache[key]=data
        return key,data

    def reserve(self,size):
        if size>BANK or size%4: raise ValueError(f'Bad tensor extent {size}')
        if not self.banks or self.banks[-1]+size>BANK: self.banks.append(0)
        off=self.banks[-1]//4
        self.banks[-1]+=size
        return len(self.banks)-1,off

    def op(self,name,groups,*params,bank=0):
        if len(params)>16 or groups<=0: raise ValueError(name)
        self.ops.append((OPS.index(name),bank,groups,*params,*([0]*(16-len(params)))))

    def weight_data(self,arrays):
        """Store an FP32 table in the current bank without emitting a dispatch."""
        data=np.concatenate([np.ravel(a) for a in arrays]).astype('<f4')
        bank,off=self.reserve(data.nbytes)
        if not self.sizing: data.tofile(self.f)
        return bank,off

    def weights(self,name,groups,arrays,*params):
        bank,off=self.weight_data(arrays)
        self.op(name,groups,off,*params,bank=bank)

    def _store_block(self,block,b,channels=None,row_scale=False):
        """Quantize rows to BF16/Q8/Q4 with FP16 scales and append to the current bank."""
        count,width=len(block),block.shape[1]
        stride=width*b//8
        if b==16: scales=0
        elif b==4: scales=1 if row_scale else width//64
        else: scales=1
        if b==16:
            nbytes=count*stride
        else:
            nbytes=count*stride+count*scales*4
        bank,off=self.reserve(nbytes)
        scale_off=off+count*stride//4
        if self.sizing:
            return bank,off,scale_off,count,nbytes
        scale_rows=[]
        for i in range(0,count,1024):
            a=block[i:i+1024]
            if b==16:
                if a.dtype!=np.uint16: a=(a.view('u4')>>16).astype('<u2')
                a.tofile(self.f)
                continue
            v=fp(a)
            if channels is not None: v=v/channels
            v=v.reshape(-1,width if (b==8 or row_scale) else 64)
            peak=np.maximum(np.abs(v).max(axis=1),1e-15)
            lim=7 if b==4 else 127
            q=(np.rint(v*(lim/peak[:,None])).clip(-lim,lim)+lim+1).astype('u1')
            if b==4:
                q=q.reshape(-1,8)
                q=q[:,:4] | (q[:,4:]<<4)
            q.tofile(self.f)
            scale_rows.append(peak/lim)
        if scales:
            np.concatenate(scale_rows).astype('<f4').tofile(self.f)
        return bank,off,scale_off,count,nbytes

    def _row_bytes(self,b,width):
        stride=width*b//8
        scales={4:width//64,8:1,16:0}[b]
        return stride+(scales*4 if b else 0)

    def _chunk_rows(self,b,width):
        limit=max(1,BANK//self._row_bytes(b,width))
        if b!=16 and limit>4: limit-=2
        return limit

    def matrix(self,x,src,dst,prec=None,expert=None,channels=None,row_scale=False,force_lanes=None,cache=None,rows_group=None):
        # Per-row Q8, 64-column Q4 scales; row_scale uses one Q4 scale per row.
        b=prec or self.precision
        if cache is not None and cache in self._mcache:
            info=self._mcache[cache]
            if info['kind']!='matrix' or info['b']!=b: raise ValueError('Weight cache mismatch: '+cache)
            width,rows,lanes=info['width'],info['rows'],info['lanes']
            row_scale=info['row_scale']; rg=info.get('rg',1)
            per=(64//lanes)*rg
            for bank,off,scale_off,count,start in info['records']:
                if src is None: continue
                if expert:
                    first,k,inp,out=expert
                    self.op('mv'+str(b),rows*k,off,scale_off,width,src,dst,rows,first,info['nexperts'],inp,out,
                            0,0,0,0,1,64,bank=bank)
                else:
                    gx=(count+per-1)//per
                    self.op('mv'+str(b),gx,off,scale_off,width,src,dst+start,0,count,
                            rg if rg>1 else 0,0,0,0,0,0,1 if row_scale else 0,1,lanes,bank=bank)
            return info['records']
        width=x.shape[-1]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        rows=x.shape[-2]
        limit=self._chunk_rows(b,width)
        if not expert and limit>=256: limit=limit//256*256
        records=[]
        lanes=64 if expert else (force_lanes or lanes_for(width,rows))
        if rows_group is None:
            rg = 2 if (self.arch==2 and not expert and rows>=8192 and width in (1536,4096,768)) else 1
        else:
            rg = max(1,int(rows_group))
        if expert: rg=1
        per=(64//lanes)*rg
        nexp=len(x) if expert else 0
        for start in range(0,rows,limit):
            chunk=x if expert else x[start:start+limit]
            block=chunk.reshape(-1,width)
            bank,off,scale_off,count,_=self._store_block(block,b,channels,row_scale)
            records.append((bank,off,scale_off,count,start))
            if src is not None:
                if expert:
                    first,k,inp,out=expert
                    self.op('mv'+str(b),rows*k,off,scale_off,width,src,dst,rows,first,nexp,inp,out,
                            0,0,0,0,1,64,bank=bank)
                else:
                    gx=(count+per-1)//per
                    self.op('mv'+str(b),gx,off,scale_off,width,src,dst+start,0,count,
                            rg if rg>1 else 0,0,0,0,0,0,1 if row_scale else 0,1,lanes,bank=bank)
        if cache is not None:
            self._mcache[cache]=dict(kind='matrix',b=b,width=width,rows=rows,lanes=lanes,
                                     row_scale=row_scale,records=records,nexperts=nexp,rg=rg)
        return records

    def matrix_up(self,gate,up,src,dst,act,cache=None):
        """Interleave gate/up row pairs and emit one fused gated-activation projection."""
        b=self.precision
        if cache is not None and cache in self._mcache:
            info=self._mcache[cache]
            if info['kind']!='up' or info['b']!=b: raise ValueError('Weight cache mismatch: '+cache)
            width,rows,lanes=info['width'],info['rows'],info['lanes']
            if src is not None:
                for bank,off,scale_off,pcnt,pstart in info['records']:
                    gx=(pcnt*lanes+63)//64
                    self.op('up'+str(b),gx,off,scale_off,width,src,dst+pstart,pcnt,act,
                            0,0,0,0,0,0,0,1,lanes,bank=bank)
            return
        width=gate.shape[-1]
        rows=gate.shape[0]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        pairbytes=2*self._row_bytes(b,width)
        limit=max(1,BANK//pairbytes)
        if b!=16 and limit>4: limit-=2
        lanes=lanes_for(width,2*rows)
        if self.sizing:
            combined=np.broadcast_to(np.uint16(0),(2*rows,width))
        else:
            combined=np.stack([gate,up],axis=1).reshape(2*rows,width)
        records=[]
        for pstart in range(0,rows,limit):
            pcnt=min(limit,rows-pstart)
            block=combined[2*pstart:2*(pstart+pcnt)]
            bank,off,scale_off,_,_=self._store_block(block,b)
            records.append((bank,off,scale_off,pcnt,pstart))
            if src is not None:
                gx=(pcnt*lanes+63)//64
                self.op('up'+str(b),gx,off,scale_off,width,src,dst+pstart,pcnt,act,
                        0,0,0,0,0,0,0,1,lanes,bank=bank)
        if cache is not None:
            self._mcache[cache]=dict(kind='up',b=b,width=width,rows=rows,lanes=lanes,records=records)

    def matrix_up_expert(self,gate,up,src,dst,first,top,out_stride,act=1,cache=None):
        """Interleave routed expert gate/up rows and emit fused expert SwiGLU projection.
        gate/up have shape [experts, rows_per_expert, width]."""
        b=self.precision
        if cache is not None and cache in self._mcache:
            info=self._mcache[cache]
            if info['kind']!='moeup' or info['b']!=b: raise ValueError('Weight cache mismatch: '+cache)
            if src is not None:
                self.op('moeup'+str(b),info['rows']*top,info['off'],info['scale_off'],info['width'],src,dst,
                        info['rows'],first,info['n'],out_stride,act,top,0,0,0,64,bank=info['bank'])
            return
        width=gate.shape[-1]
        rows=gate.shape[1]
        n=gate.shape[0]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        if self.sizing:
            block=np.broadcast_to(np.uint16(0),(n*2*rows,width))
        else:
            combined=np.stack([gate,up],axis=2).reshape(n*2*rows,width)
            block=combined
        bank,off,scale_off,_,_=self._store_block(block,b)
        if src is not None:
            self.op('moeup'+str(b),rows*top,off,scale_off,width,src,dst,rows,first,n,out_stride,act,top,
                    0,0,0,64,bank=bank)
        if cache is not None:
            self._mcache[cache]=dict(kind='moeup',b=b,width=width,rows=rows,n=n,off=off,
                                     scale_off=scale_off,bank=bank)

    def matrix_down_mix(self,wd,src,dst,first,top,cache=None):
        """Pack routed expert down weights [E, rows, width] and emit fused weighted down+mix."""
        b=self.precision
        if cache is not None and cache in self._mcache:
            info=self._mcache[cache]
            if info['kind']!='moedown' or info['b']!=b: raise ValueError('Weight cache mismatch: '+cache)
            if src is not None:
                self.op('moedown'+str(b),info['rows'],info['off'],info['scale_off'],info['width'],src,dst,
                        info['rows'],first,info['n'],top,0,0,0,0,0,64,bank=info['bank'])
            return
        width=wd.shape[-1]; rows=wd.shape[1]; n=wd.shape[0]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        if self.sizing:
            block=np.broadcast_to(np.uint16(0),(n*rows,width))
        else:
            block=wd.reshape(n*rows,width)
        bank,off,scale_off,_,_=self._store_block(block,b)
        if src is not None:
            self.op('moedown'+str(b),rows,off,scale_off,width,src,dst,rows,first,n,top,0,0,0,0,0,64,bank=bank)
        if cache is not None:
            self._mcache[cache]=dict(kind='moedown',b=b,width=width,rows=rows,n=n,off=off,scale_off=scale_off,bank=bank)

    def matrix_split(self,arrays,dsts,src,prec=None,cache=None):
        """Concatenate row blocks into one projection writing up to four destinations."""
        b=prec or self.precision
        if cache is not None and cache in self._mcache:
            info=self._mcache[cache]
            if info['kind']!='split' or info['b']!=b: raise ValueError('Weight cache mismatch: '+cache)
            width,rows,lanes,lens4=info['width'],info['rows'],info['lanes'],info['lens']
            dsts4=(list(dsts)+[0,0,0,0])[:4]
            if src is not None:
                for bank,off,scale_off,count,start in info['records']:
                    gx=(count*lanes+63)//64
                    self.op('split'+str(b),gx,off,scale_off,width,src,start,
                            *lens4,*dsts4,count,1,lanes,bank=bank)
            return
        width=arrays[0].shape[1]
        if width%64: raise ValueError('Projection width must be a multiple of 64')
        if any(a.shape[1]!=width for a in arrays): raise ValueError('Split width mismatch')
        lens=[int(a.shape[0]) for a in arrays]
        rows=sum(lens)
        limit=self._chunk_rows(b,width)
        lanes=lanes_for(width,rows)
        lens4=(lens+[0,0,0,0])[:4]
        dsts4=(list(dsts)+[0,0,0,0])[:4]
        if self.sizing:
            combined=np.broadcast_to(np.uint16(0),(rows,width))
        else:
            combined=np.concatenate([np.asarray(a) for a in arrays],axis=0)
        records=[]
        for start in range(0,rows,limit):
            count=min(limit,rows-start)
            block=combined[start:start+count]
            bank,off,scale_off,_,_=self._store_block(block,b)
            records.append((bank,off,scale_off,count,start))
            if src is not None:
                gx=(count*lanes+63)//64
                self.op('split'+str(b),gx,off,scale_off,width,src,start,
                        *lens4,*dsts4,count,1,lanes,bank=bank)
        if cache is not None:
            self._mcache[cache]=dict(kind='split',b=b,width=width,rows=rows,lanes=lanes,
                                     lens=lens4,records=records)

    def linear(self,key,rows,cols,src,dst,prec=None):
        self.matrix(self.source.read(key+'.weight',rows,cols),src,dst,prec)

    def write_embed_bf16(self,emb,tails=()):
        """Write BF16 rows; small tail tensors are stored once per bank beside them."""
        v,d=emb.shape; rowbytes=d*2
        tail_bytes=sum(a.nbytes for _,a in tails)
        maxrows=max(1,(BANK-tail_bytes)//rowbytes)
        if maxrows>=256: maxrows=maxrows//256*256
        records=[]
        for start in range(0,v,maxrows):
            count=min(maxrows,v-start)
            if not self.banks: self.banks.append(0)
            idx=len(self.banks)-1
            missing=[(k,a) for k,a in tails if idx not in self._tables.setdefault(k,{})]
            need_tail=sum(a.nbytes for _,a in missing)
            need=count*rowbytes+need_tail
            if self.banks[idx]+need>BANK:
                self.banks.append(0); idx+=1
                missing=[(k,a) for k,a in tails if idx not in self._tables.setdefault(k,{})]
                need_tail=sum(a.nbytes for _,a in missing)
                need=count*rowbytes+need_tail
            off=self.banks[idx]//4
            self.banks[idx]+=need
            pos=off+count*rowbytes//4
            for k,a in missing:
                self._tables[k][idx]=pos; pos+=a.nbytes//4
            if not self.sizing:
                a=emb[start:start+count]
                if a.dtype!=np.uint16: a=(a.view('u4')>>16).astype('<u2')
                a.tofile(self.f)
                for k,t in missing: t.tofile(self.f)
            offs={k:self._tables[k][idx] for k,_ in tails}
            records.append((idx,off,count,start,offs))
        return records

    def _norm_weight(self,key):
        w=fp(self.source.read(key+'.weight',self.d))
        if self.arch!=2: w=w+1
        if key in ('norm','final_norm') and self.head_channels is not None:
            w=(w*self.head_channels).astype('f4')
        return w

    def norm(self,key,src,dst,add=0):
        self.weights('norm',1,[self._norm_weight(key)],self.d,src,dst,add)

    def norm_add(self,key,src,residual,out):
        """Fused pre-norm residual add: H += T; N = rmsnorm(H)*w."""
        self.weights('norm',1,[self._norm_weight(key)],
                     self.d,src,residual,0,1,out)

    def norm_chain(self,key_post,key_next,src,residual,out):
        """Post-norm on src, residual add into H, then next pre-norm into out (one dispatch)."""
        wp=self._norm_weight(key_post)
        wn=self._norm_weight(key_next)
        self.weights('norm',1,[wp,wn],self.d,src,residual,0,2,self.d,out)

    def dense(self,key,width,output):
        gate=self.source.read(key+'gate_proj.weight',width,self.d)
        up=self.source.read(key+'up_proj.weight',width,self.d)
        self.matrix_up(gate,up,N,F,self.arch)
        self.linear(key+'down_proj',self.d,width,F,output)

    def attention(self,key,local=False):
        c,d=self.c,self.d
        nh,nk,hd=c['num_attention_heads'],c['num_key_value_heads'],c['head_dim']
        q,k=nh*hd,nk*hd
        qrows=q*(1+self.arch)
        qw=self.source.read(key+'q_proj.weight',qrows,d)
        kw=self.source.read(key+'k_proj.weight',k,d)
        vw=self.source.read(key+'v_proj.weight',k,d)
        self.matrix_split([qw,kw,vw],[Q,K,V],N)
        win=min(self.cap,c.get('sliding_window',512)) if local else self.cap
        rp=c.get('rope_parameters') or {}
        rp=rp.get('sliding_attention' if local else 'full_attention',rp)
        theta=rp.get('rope_theta',c.get('rope_local_base_freq',10000) if local else c.get('rope_theta',1e7 if self.arch else 1e6))
        scale=1 if local else (c.get('rope_scaling') or rp).get('factor',1)
        rot=64 if self.arch else hd
        inv=(float(theta)**(-np.arange(0,rot,2,dtype='f8')/rot)/scale).astype('f4')
        norms=[fp(self.source.read(key+x+'_norm.weight',hd))+1 for x in 'qk']
        ring=win+8
        tkey,tdata=self._rope_table(theta,rot)
        extra=(2*hd+rot//2)*4
        bank,table_off=self._shared(tkey,tdata,extra)
        self.weights('rope',nh+nk,norms+[inv],nh,nk,hd,rot,self.arch,self.state,ring,table_off,1)
        groups=4 if self.arch else 8
        self.op('attention',nh*groups,nh,nk,hd,self.arch,self.state,win,groups,bits(c.get('query_pre_attn_scalar',hd)**-.5),ring)
        self.op('merge',nh,hd,self.arch,groups)
        self.state+=2*k*ring
        self.linear(key+'o_proj',d,q,ATT,T)

    def compile(self,layer):
        d,v=self.d,self.v
        emb=self.source.read('embed.weight' if self.arch==2 else 'embed_tokens.weight',v,d)
        tied=self.c.get('tie_word_embeddings',True)
        if tied:
            head_src=emb
        else:
            name=next(k for k in ('lm_head.weight','language_model.lm_head.weight','model.lm_head.weight') if k in self.source.index)
            head_src=self.source.read(name,v,d,absolute=True)
        self.head_channels=None; inv=None
        if self.precision!=16:
            if self.sizing:
                chans=np.ones(d,dtype='f4')
            else:
                sample=head_src[::16]
                chans=np.sqrt(np.mean(fp(sample).astype('f4')**2,axis=0)).clip(min=1e-4).astype('f4')
            self.head_channels=chans
            inv=np.ascontiguousarray(1.0/chans,dtype='<f4')
        first_key=getattr(layer,'fused_input_norm',None)
        tails=[]
        if inv is not None and tied:
            tails.append(('headscale',inv))
        if first_key:
            nw=np.ascontiguousarray(self._norm_weight(first_key),dtype='<f4')
            tails.append(('embednorm',nw))
        embed=self.write_embed_bf16(emb,tails)
        if not tied:
            htails=[('headscale',inv)] if inv is not None else []
            head_records=self.write_embed_bf16(head_src,htails)
        else:
            head_records=embed
        if first_key:
            for bank,off,count,start,offs in embed:
                self.op('embednorm',1,off,offs['embednorm'],d,start,count,
                        bits(1 if self.arch else d**.5),bank=bank)
        else:
            for bank,off,count,start,offs in embed:
                self.op('embed',d//64,off,d,start,count,bits(1 if self.arch else d**.5),bank=bank)
        self.final_norm_done=False
        for i in range(self.c['num_hidden_layers']):
            layer(self,i)
        self.prefill=len(self.ops)
        if not self.final_norm_done:
            self.norm('norm',H,N)
        if self.precision==16:
            lanes=lanes_for(d,v)
            for bank,off,count,start,offs in head_records:
                gx=(count*lanes+63)//64
                self.op('mv16',gx,off,0,d,N,LOGITS+start,0,count,0,0,0,0,0,0,0,1,lanes,bank=bank)
        else:
            bits_q=8 if self.mode=='q8' else 4
            head_lanes=32 if self.arch==1 else (16 if (d==640 and self.mode in ('mixed','q8')) else None)
            self.matrix(head_src,N,LOGITS,bits_q,channels=self.head_channels,
                        row_scale=(bits_q==4),force_lanes=head_lanes)
        candidates=v//64
        if candidates*64!=v: raise ValueError('Vocabulary must be a multiple of 64')
        if self.precision==16:
            self.op('maxima',candidates,v,1)
        else:
            for idx,(bank,off,count,start,offs) in enumerate(head_records):
                self.op('rerank',candidates,off,d,start,count,1,offs['headscale'],
                        1 if idx==0 else 0,bank=bank)
        self.op('final',1,candidates,1)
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
