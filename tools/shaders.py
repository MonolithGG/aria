"""Build and cache Aria SPIR-V compute pipelines for all supported model families."""
from pathlib import Path
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
os.chdir(root)
glsl = shutil.which('glslangValidator') or next(
    (p for p in [
        Path('build/glslangValidator.exe'),
        Path(os.getenv('DUNA_ROOT', root.parent/'duna')) / 'build/glslangValidator.exe',
        Path(os.getenv('VULKAN_SDK', '.')) / 'Bin/glslangValidator.exe',
    ] if os.name == 'nt' and p.exists()),
    None,
)
if not glsl:
    sys.exit('glslangValidator is required. See README.md.')

def build_family(family: str, targets):
    src = Path('models_spec') / family / 'shaders'
    dst = Path('bin') / family
    gen = Path('build/aria') / family
    dst.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)
    common = (src / 'common.glsl').read_text()
    weights = (src / 'weights.glsl').read_text() if family != 'shared' else ''

    def compile_one(entry):
        name, shader, defs = entry
        if defs.get('RAW'):
            code = (src / (shader + '.glsl')).read_text()
        else:
            code = '#version 450\n' + common + '\n'
            code += ''.join(f'#define {k} {v}\n' for k, v in defs.items())
            if 'BITS' in defs:
                code += weights + '\n'
            code += (src / (shader + '.glsl')).read_text()
        inp = gen / (name + '.comp')
        out = dst / (name + '.spv')
        if inp.exists() and out.exists() and inp.read_text() == code:
            return
        inp.write_text(code)
        temp = out.with_suffix('.tmp')
        subprocess.run([str(glsl), '-V', '--target-env', 'vulkan1.1', '--quiet', str(inp), '-o', str(temp)], check=True)
        temp.replace(out)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(compile_one, targets))
    print(f'SPIR-V [{family}]', len(targets))

from runpy import run_path
for family in ('gemma3','qwen3_5'):
    build_family(family, run_path(str(Path('models_spec')/family/'targets.py'))['targets'])

shared = ['embed','norm','add','activate','rope','attention','merge','conv','delta','route','mix','advance','maxima','final','rerank']
build_family('shared', [(name,name,{}) for name in shared] +
             [('mv'+str(b),'mv',dict(BITS=b)) for b in (4,8,16)])
