"""Aria text frontend and persistent subprocess API."""
from pathlib import Path
import argparse,os,random,subprocess,sys,json,statistics
from tokenizers import Tokenizer
from functools import lru_cache
from pack import ROOT, DEFAULT, pack
DEFAULT_ARGS=[32,64,32,64,16,8,8]
@lru_cache(maxsize=2)
def tokenizer_at(folder):
    return Tokenizer.from_file(str(folder/'tokenizer.json'))
class Aria:
    def __init__(self,model=DEFAULT,mode='mixed',params=None,exe='bin/aria.exe'):
        self.model=Path(model).resolve()
        self.tokenizer=tokenizer_at(self.model)
        self.params=params or ([32,64,32,64,32,8,16] if mode in ('bf16','q4') else DEFAULT_ARGS)
        self.mode=mode
        binary=pack(self.model,"mixed" if mode=="fast" else mode)
        self.p=subprocess.Popen([ROOT/exe,binary,*map(str,self.params),str(int(mode=="mixed"))],cwd=ROOT,stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,text=True,encoding='utf8',bufsize=1)
        ready=self.line().split(' ',2)
        if ready[0]!='READY': raise RuntimeError('Initialization failed')
        self.load_time=float(ready[1])
        self.device=ready[2]
    def line(self):
        msg=self.p.stdout.readline()
        if not msg: raise RuntimeError(f'Aria stopped (code {self.p.wait()})')
        return msg.strip()
    def generate(self,prompt,count,stop=True,dump='-',stream=False,rep_penalty=1.0,rep_window=64,temperature=0.0,min_p=0.05,seed=None):
        ids=self.tokenizer.encode(prompt).ids if isinstance(prompt,str) else list(prompt)
        if not ids or ids[0]!=2: ids=[2]+ids
        if any(x<0 or x>=262144 for x in ids) or not (1<=count<=32769-len(ids)):
            raise ValueError('A entrada precisa usar IDs válidos e caber no contexto de 32768 posições.')
        if any(c.isspace() for c in str(dump)): raise ValueError('Invalid dump path')
        if seed is None: seed=random.getrandbits(32) if temperature>0 else 1
        self.p.stdin.write(f"CFG {float(rep_penalty):.6g} {int(rep_window)} {float(temperature):.6g} {float(min_p):.6g} {int(seed)&0xffffffff}\n")
        self.p.stdin.write(f"{count} {int(stop)} {dump} "+' '.join(map(str,ids))+'\n')
        self.p.stdin.flush()
        tokens=[]
        printed=''
        while True:
            fields=self.line().split()
            if fields[0]=='TOK':
                tokens.extend(map(int,fields[1:]))
                if stream:
                    text=self.tokenizer.decode(tokens)
                    if not text.endswith('\ufffd'):
                        print(text[len(printed):],end='',flush=True)
                        printed=text
            elif fields[0]=='DONE':
                _,n,m,first,secs=fields
                if int(n)!=len(ids) or int(m)!=len(tokens): raise RuntimeError('Invalid response')
                if stream: print()
                return dict(ids=tokens,text=self.tokenizer.decode(tokens),prompt=len(ids),count=len(tokens),
                            first_ms=float(first)*1000,prompt_tps=len(ids)/float(first),
                            decode_tps=(len(tokens)-1)/max(float(secs),1e-12),decode_ms=float(secs)*1000)
            else: raise RuntimeError('Invalid engine response')
    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write('EXIT\n');self.p.stdin.flush()
        self.p.wait(timeout=15)
        self.p.stdin.close();self.p.stdout.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def main():
    parser=argparse.ArgumentParser(description='Aria | Gemma 3 270M com Duna')
    parser.add_argument('prompt',nargs='?')
    parser.add_argument('--model',type=Path,default=DEFAULT)
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--mode',type=str.lower,choices=['bf16','q8','mixed','fast','q4'],default='mixed')
    parser.add_argument('--bench',type=int,default=0,metavar='REPETICOES')
    parser.add_argument('--params',type=int,nargs=7)
    parser.add_argument('--temp',type=float,default=None,help='Temperatura de amostragem (padrao: 0.7; 0 = guloso)')
    parser.add_argument('--rep-penalty',type=float,default=None,help='Penalidade de repeticao (padrao: 1.15; 1.0 = desligada)')
    parser.add_argument('--rep-window',type=int,default=64,help='Janela de tokens recentes para penalidade (max 64)')
    parser.add_argument('--min-p',type=float,default=0.05,help='Corte min-p na amostragem (padrao: 0.05)')
    parser.add_argument('--seed',type=int,default=None,help='Semente para amostragem reproduzivel')
    parser.add_argument('--greedy',action='store_true',help='Forca decodificacao gulosa pura (argmax)')
    a=parser.parse_args()
    with Aria(a.model,a.mode,a.params) as ai:
        print(f'Aria | {ai.device} | {ai.mode} | {ai.load_time:.2f} s para carregar',file=sys.stderr)
        if a.bench:
            prompt=a.prompt or 'The capital of France is'
            temp=0.0 if (a.greedy or a.temp is None) else a.temp
            rep=1.0 if (a.greedy or a.rep_penalty is None) else a.rep_penalty
            kw=dict(rep_penalty=rep,rep_window=a.rep_window,temperature=temp,min_p=a.min_p,seed=a.seed or 1)
            ai.generate(prompt,9,stop=False,**kw)
            rows=[ai.generate(prompt,a.tokens,stop=False,**kw) for _ in range(a.bench)]
            print(json.dumps({k:statistics.median(r[k] for r in rows) for k in ['first_ms','prompt_tps','decode_tps']}))
            return
        temp=0.0 if a.greedy else (0.7 if a.temp is None else a.temp)
        rep=1.0 if a.greedy else (1.15 if a.rep_penalty is None else a.rep_penalty)
        while True:
            try: prompt=a.prompt if a.prompt is not None else input('Início do texto (Enter para sair) > ')
            except (EOFError,KeyboardInterrupt):break
            if not prompt:break
            print(prompt,end='',flush=True)
            r=ai.generate(prompt,a.tokens,stream=True,rep_penalty=rep,rep_window=a.rep_window,temperature=temp,min_p=a.min_p,seed=a.seed)
            print(f"{r['count']} tokens | primeiro em {r['first_ms']:.2f} ms | {r['decode_tps']:.2f} tokens/s",file=sys.stderr)
            if a.prompt is not None:break
if __name__=='__main__':main()
