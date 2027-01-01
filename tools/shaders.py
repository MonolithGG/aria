"""Build and cache Aria SPIR-V compute pipelines for all supported model families."""
from pathlib import Path
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
os.chdir(root)
glsl = shutil.which('glslangValidator') or next(
    (p for p in [
        Path('build/glslangValidator.exe'),
        root.parent / 'duna/build/glslangValidator.exe',
        Path(os.getenv('VULKAN_SDK', '.')) / 'Bin/glslangValidator.exe',
    ] if p.exists()),
    None,
)
if not glsl:
    sys.exit('glslangValidator.exe is required. See README.md.')

def build_family(family: str, targets):
    src = Path('shaders') / family
    dst = Path('bin') / family
    gen = Path('build/aria') / family
    dst.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)
    common = (src / 'common.glsl').read_text()
    weights = (src / 'weights.glsl').read_text()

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

# Gemma 3 270M targets
gemma_targets = [(s, s, {}) for s in ['norm', 'rope', 'attention', 'merge', 'max', 'advance']]
gemma_targets += [('final', 'max', {'FINAL': 1}), ('rerank', 'rerank', {'BITS': 16})]
for bits in [16, 8, 4]:
    if bits == 16:
        gemma_targets.append((f'embed{bits}', 'norm', dict(BITS=bits, EMBED=1)))
    for kind, width in enumerate([640, 1024, 640, 2048, 640]):
        for lanes in ([4, 8, 16, 32, 64] if kind == 4 else [8, 16, 32, 64]):
            if kind < 4:
                gemma_targets.append((f'prefill{kind}_{bits}_{lanes}', 'prefill', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
            gemma_targets.append((f'mv{kind}_{bits}_{lanes}', 'mv', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))

# Qwen3.5-2B targets
qwen_targets = [(s, s, {}) for s in ['norm', 'conv1d', 'deltanet', 'rope', 'attention', 'merge', 'max', 'advance']]
qwen_targets += [('final', 'max', {'FINAL': 1}), ('rerank', 'rerank', {'BITS': 16}), ('copy_state', 'copy_state', {'RAW': 1})]
for bits in [16, 8, 4]:
    if bits == 16:
        qwen_targets.append((f'embed{bits}', 'norm', dict(BITS=bits, EMBED=1)))
    for kind, width in enumerate([2048, 2048, 2048, 6144, 2048]):
        for lanes in ([4, 8, 16, 32, 64] if kind == 4 else [8, 16, 32, 64]):
            if kind < 4:
                qwen_targets.append((f'prefill{kind}_{bits}_{lanes}', 'prefill', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
            qwen_targets.append((f'mv{kind}_{bits}_{lanes}', 'mv', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))

build_family('gemma3', gemma_targets)
build_family('qwen3_5', qwen_targets)
