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
            pre = f"#define LOCAL_SIZE {defs['LOCAL_SIZE']}\n" if 'LOCAL_SIZE' in defs else ''
            code = '#version 450\n' + pre + common + '\n'
            code += ''.join(f'#define {k} {v}\n' for k, v in defs.items() if k != 'LOCAL_SIZE')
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

shared = ['embed','embednorm','norm','add','activate','rope','attention','merge','conv','delta','route','mix','advance','maxima','final','rerank','reinject','reinjectb','routeb']
batched = ['embedb','normb','addb','activateb','ropeb','attentionb','mergeb','convb','deltab','advanceb']
targets = [(name,name,{}) for name in shared] + \
          [(name,name,dict(BATCH=1)) for name in batched] + \
          [('copystate','copystate',dict(RAW=1)), ('embednormb','embednorm',dict(BATCH=1))]
for width in (640,1024,2048,1536):
    targets.append(('norm_w' + str(width), 'norm', dict(WIDTH=width, FIXED=1, FIXED_WIDTH=1)))
    targets.append(('normb_w' + str(width), 'normb', dict(BATCH=1, WIDTH=width, FIXED=1, FIXED_WIDTH=1)))
for width in (640,1024,2048,6144,1536):
    targets.append(('embednorm_w' + str(width), 'embednorm', dict(WIDTH=width, FIXED_WIDTH=1)))
    targets.append(('embednormb_w' + str(width), 'embednorm', dict(BATCH=1, WIDTH=width, FIXED_WIDTH=1)))
for name, rdefs in [('rope_d256_r256_a0', dict(HEAD_DIM=256, ROT_DIM=256, ARCH=0)),
                    ('rope_d128_r128_a0', dict(HEAD_DIM=128, ROT_DIM=128, ARCH=0)),
                    ('rope_d256_r64_a1', dict(HEAD_DIM=256, ROT_DIM=64, ARCH=1)),
                    ('rope_d128_r128_a2', dict(HEAD_DIM=128, ROT_DIM=128, ARCH=0, SKIP_NORM=1))]:
    targets.append((name, 'rope', rdefs))
    targets.append((name.replace('rope_', 'ropeb_'), 'ropeb', dict(rdefs, BATCH=1)))
for hd in (128, 256):
    targets.append(('attention_d' + str(hd), 'attention', dict(HEAD_DIM=hd)))
    targets.append(('attentionb_d' + str(hd), 'attentionb', dict(BATCH=1, HEAD_DIM=hd)))
for arch in (0, 1):
    targets.append(('merge_a' + str(arch), 'merge', dict(MERGE_ARCH=arch)))
    targets.append(('mergeb_a' + str(arch), 'mergeb', dict(BATCH=1, MERGE_ARCH=arch)))
for base, shader, batched_shader in [('mv','mv',False),('mvb','mvb',True),
                                     ('up','up',False),('upb','up',True),
                                     ('split','split',False),('splitb','split',True)]:
    for b in (4,8,16):
        for lanes in (8,16,32,64):
            suffix = '' if lanes == 64 else '_' + str(lanes)
            defs = dict(BITS=b, LANES=lanes, ELEMS=8)
            if batched_shader: defs['BATCH'] = 1
            targets.append((base + str(b) + suffix, shader, defs))
            for width in (640,1024,2048,6144):
                wdefs = dict(defs, WIDTH=width, FIXED_WIDTH=1)
                if width==6144: wdefs['PARTIAL']=1
                targets.append((base + str(b) + suffix + '_w' + str(width), shader, wdefs))
            for e4w in (640, 6144):
                targets.append((base + str(b) + suffix + '_w' + str(e4w) + '_e4', shader, dict(defs, WIDTH=e4w, ELEMS=4, FIXED_WIDTH=1, **({'PARTIAL':1} if e4w==6144 else {}))))
# Pascal Mini: batched prefill variants.
for b in (4,8,16):
    targets.append(('moeupb' + str(b), 'moeupb', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1536, FIXED_WIDTH=1)))
    targets.append(('moedownb' + str(b), 'moedownb', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1408, FIXED_WIDTH=1, BOUNDS=1)))
    for width,lanes in ((1536,64),(4096,64),(768,32)):
        suffix='' if lanes==64 else '_'+str(lanes)
        targets.append(('mvb'+str(b)+suffix+'_w'+str(width), 'mvb',
                        dict(BITS=b, LANES=lanes, ELEMS=8, WIDTH=width, FIXED_WIDTH=1)))
    targets.append(('upb'+str(b)+'_w1536', 'up', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1536, FIXED_WIDTH=1, BATCH=1)))
    targets.append(('splitb'+str(b)+'_w1536', 'split', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1536, FIXED_WIDTH=1, BATCH=1)))
# Pascal Mini: specialized matrix-vector widths and fused routed-expert SwiGLU.
for b in (4,8,16):
    targets.append(('moeup' + str(b), 'moeup', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1536, FIXED_WIDTH=1)))
    targets.append(('moedown' + str(b), 'moedown', dict(BITS=b, LANES=64, ELEMS=8, WIDTH=1408, FIXED_WIDTH=1, BOUNDS=1)))
    for lanes in (8,16,32,64):
        suffix = '' if lanes == 64 else '_' + str(lanes)
        for width in (1536,4096,768,1408):
            wdefs = dict(BITS=b, LANES=lanes, ELEMS=8, WIDTH=width, FIXED_WIDTH=1)
            if width in (768,1408): wdefs['BOUNDS'] = 1
            targets.append(('mv' + str(b) + suffix + '_w' + str(width), 'mv', wdefs))
        for base, shader in (('up','up'),('split','split')):
            wdefs = dict(BITS=b, LANES=lanes, ELEMS=8, WIDTH=1536, FIXED_WIDTH=1)
            targets.append((base + str(b) + suffix + '_w1536', shader, wdefs))
for b in (4,8,16):
    for width,lanes in ((1536,64),(4096,64),(768,32)):
        suffix='' if lanes==64 else '_'+str(lanes)
        for rg in (2,4,8):
            targets.append(('mv'+str(b)+suffix+'_w'+str(width)+'_r'+str(rg),'mvr',
                            dict(BITS=b,LANES=lanes,ELEMS=8,ROWS=rg,WIDTH=width,FIXED_WIDTH=1)))
for b in (4,8,16):
    ls = 128 if b == 16 else 256
    targets.append(('mvbt'+str(b), 'mvbt', dict(BITS=b, LOCAL_SIZE=ls)))
    targets.append(('splitbt'+str(b), 'splitbt', dict(BITS=b, LOCAL_SIZE=ls)))
    targets.append(('upbt'+str(b), 'upbt', dict(BITS=b, LOCAL_SIZE=256)))
    for lanes in (16,32,64):
        targets.append(('upd'+str(b)+'_'+str(lanes), 'upd', dict(BITS=b, LANES=lanes)))
        for elems in (8,16):
            targets.append(('mvd1_'+str(b)+'_'+str(lanes)+'_e'+str(elems), 'mvd1', dict(BITS=b, LANES=lanes, ELEMS=elems, ROW_SCALE=0)))
            targets.append(('upd1_'+str(b)+'_'+str(lanes)+'_e'+str(elems), 'upd1', dict(BITS=b, LANES=lanes, ELEMS=elems)))
            targets.append(('splitd1_'+str(b)+'_'+str(lanes)+'_e'+str(elems), 'splitd1', dict(BITS=b, LANES=lanes, ELEMS=elems)))
            if b == 4:
                targets.append(('mvd1_4s_'+str(lanes)+'_e'+str(elems), 'mvd1', dict(BITS=4, LANES=lanes, ELEMS=elems, ROW_SCALE=1)))
        for rpt in (2,4):
            targets.append(('mvd'+str(b)+'_'+str(lanes)+'_r'+str(rpt), 'mvd', dict(BITS=b, LANES=lanes, RPT=rpt, ROW_SCALE=0)))
            targets.append(('splitd'+str(b)+'_'+str(lanes)+'_r'+str(rpt), 'splitd', dict(BITS=b, LANES=lanes, RPT=rpt)))
            if b == 4:
                targets.append(('mvd4s_'+str(lanes)+'_r'+str(rpt), 'mvd', dict(BITS=4, LANES=lanes, RPT=rpt, ROW_SCALE=1)))
    if b in (8,16):
        targets.append(('mvd1_'+str(b)+'_32_e4', 'mvd1', dict(BITS=b, LANES=32, ELEMS=4, ROW_SCALE=0)))
        for lanes, elems, fw in ((32,4,640),(16,16,768),(64,16,1024),(64,16,2048)):
            targets.append((f'mvd1_{b}_{lanes}_e{elems}_w{fw}', 'mvd1',
                            dict(BITS=b, LANES=lanes, ELEMS=elems, ROW_SCALE=0, FIXED_WIDTH=fw)))
        targets.append((f'mvd1_{b}_64_e8_w1536', 'mvd1', dict(BITS=b, LANES=64, ELEMS=8, ROW_SCALE=0, FIXED_WIDTH=1536)))
        if b == 8:
            targets.append(('mvd1_8_64_e16_w4096', 'mvd1', dict(BITS=8, LANES=64, ELEMS=16, ROW_SCALE=0, FIXED_WIDTH=4096)))
            targets.append(('upd1_8_32_e16_w1536', 'upd1', dict(BITS=8, LANES=32, ELEMS=16, FIXED_WIDTH=1536)))
        for lanes, elems, fw in ((16,8,640),(64,16,2048)):
            targets.append((f'upd1_{b}_{lanes}_e{elems}_w{fw}', 'upd1',
                            dict(BITS=b, LANES=lanes, ELEMS=elems, FIXED_WIDTH=fw)))
    for name in ('moeupd','moedownd','moeupbt','moedownbt'):
        targets.append((name+str(b), name, dict(BITS=b)))
targets.append(('mvd4s_w640', 'mvd4s_w640', {}))
for name in ('deltaconv','deltarec','deltanorm'):
    targets.append((name, name, {}))
    targets.append((name+'b', name+'b', dict(BATCH=1)))
build_family('shared', targets)
