"""Build and cache Aria compute pipelines for Duna."""
from pathlib import Path
import os,shutil,subprocess,hashlib,sys
from concurrent.futures import ThreadPoolExecutor

root=Path(__file__).resolve().parents[1]
os.chdir(root)
dst=Path('bin')
dst.mkdir(exist_ok=True)
src=Path('shaders')
gen=Path('build/aria')
gen.mkdir(parents=True,exist_ok=True)
glsl=shutil.which('glslangValidator') or next((p for p in [Path('build/glslangValidator.exe'),Path(os.getenv('VULKAN_SDK','.'))/'Bin/glslangValidator.exe'] if p.exists()),None)
if not glsl: sys.exit('glslangValidator.exe is required. See README.md.')
common=(src/'common.glsl').read_text()
weights=(src/'weights.glsl').read_text()
def compile_one(entry):
    name,shader,defs=entry
    code='#version 450\n'+common+'\n'
    code+=''.join(f'#define {k} {v}\n' for k,v in defs.items())
    if 'BITS' in defs: code+=weights+'\n'
    code+=(src/(shader+'.glsl')).read_text()
    inp=gen/(name+'.comp')
    out=dst/(name+'.spv')
    if inp.exists() and out.exists() and inp.read_text()==code: return
    inp.write_text(code)
    temp=out.with_suffix('.tmp')
    subprocess.run([glsl,'-V','--target-env','vulkan1.1','--quiet',inp,'-o',temp],check=True)
    temp.replace(out)

targets=[(s,s,{}) for s in ['norm','rope','attention','merge','max','advance']]
targets+=[('final','max',{'FINAL':1}),('rerank','rerank',{'BITS':16})]
for bits in [16,8,4]:
    if bits==16: targets.append((f'embed{bits}','norm',dict(BITS=bits,EMBED=1)))
    for kind,width in enumerate([640,1024,640,2048,640]):
        for lanes in ([4,8,16,32,64] if kind==4 else [8,16,32,64]):
            if kind<4:
                targets.append((f'prefill{kind}_{bits}_{lanes}','prefill',dict(BITS=bits,KIND=kind,WIDTH=width,LANES=lanes)))
            targets.append((f'mv{kind}_{bits}_{lanes}','mv',dict(BITS=bits,KIND=kind,WIDTH=width,LANES=lanes)))
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(compile_one,targets))
print('SPIR-V',len(targets))
