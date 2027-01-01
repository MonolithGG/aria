"""Convert a local BF16 model directory or a legacy Aria file into a portable pack."""
import argparse, os, shutil, struct, tempfile
from pathlib import Path
from tokenizers import Tokenizer
from models_spec.profiles import profile, write_graph
from bundle import inspect, MODES, LIMIT
from models_spec import ROOT, resolve_model, detect_family, get_spec

def pack(source, mode=None, capacity=None, output=None, tokenizer=None, force=False):
    src = resolve_model(source)
    legacy = inspect(src) if src.suffix.lower() == '.aria' else None
    family = legacy.family if legacy else detect_family(src)
    spec = get_spec(family)
    if legacy and (legacy.tokenizer_size or mode or capacity is not None):
        raise ValueError('For legacy conversion omit mode and context. Portable files are already ready.')
    mode = legacy.mode if legacy else (mode or 'mixed')
    cap = legacy.capacity if legacy else (spec.CAPACITY if capacity is None else capacity)
    if mode not in MODES.values() or not 1 <= cap <= spec.CAPACITY:
        raise ValueError('Invalid precision or context size.')
    version = 1
    if not legacy:
        module, name, cfg = profile(src,spec.ARCH_ID)
        # Preserve the tuned ABI for existing models. Shards use the banked path.
        if (name not in ('270M','2B') or len(list(src.glob('*.safetensors'))) != 1
                or not cfg.get('tie_word_embeddings',True)
                or (name=='270M' and (cfg.get('eos_token_id')!=1 or not (src/'model.safetensors').is_file()))
                or (name=='2B' and not any((src/f).is_file() for f in ('model.safetensors','model.safetensors-00001-of-00001.safetensors')))):
            version = 2
            if capacity is None:
                cap = min(4096 if name=="27B" else 8192,spec.CAPACITY)
    tok = Path(tokenizer) if tokenizer else (spec.DEFAULT if legacy else src)/'tokenizer.json'
    if not 0 < tok.stat().st_size <= LIMIT:
        raise ValueError('Invalid tokenizer size.')
    data = tok.read_bytes()
    Tokenizer.from_buffer(data)
    stem = spec.DEFAULT.name if legacy else src.name
    suffix = '' if cap == spec.CAPACITY else f'-ctx{cap}'
    dst = Path(output) if output else ROOT/'models'/f'{stem}-{mode}{suffix}.aria'
    dst = dst.expanduser().resolve()
    if dst.suffix.lower() != '.aria' or dst == src:
        raise ValueError('Choose a separate .aria output file.')
    if dst.exists() and not force:
        raise FileExistsError(f'{dst} already exists. Use --force to replace it.')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp)/'weights.aria'
        if legacy:
            shutil.copyfile(src, work)
        else:
            if version==2:
                write_graph(src,work,cfg,mode,cap,spec.ARCH_ID,module)
            else:
                spec.pack(src, mode, cap, work)
        with work.open('r+b') as f:
            f.seek(48)
            f.write(struct.pack('<III', version, cap, len(data)))
            f.seek(0, os.SEEK_END)
            f.write(data)
        info = inspect(work)
        if (info.family,info.capacity,info.mode) != (family,cap,mode):
            raise ValueError('Pack verification failed.')
        if force:
            work.replace(dst)
        else:
            work.rename(dst)
    return dst

def main():
    p = argparse.ArgumentParser(prog='aria pack', description=__doc__)
    p.add_argument('source', help='Local model folder or legacy .aria')
    p.add_argument('-o','--output')
    p.add_argument('-q','--mode',choices=MODES.values())
    p.add_argument('-c','--context',type=int)
    p.add_argument('--tokenizer',help='Local tokenizer.json override')
    p.add_argument('--force',action='store_true')
    a = p.parse_args()
    try:
        path = pack(a.source,a.mode,a.context,a.output,a.tokenizer,a.force)
        print(inspect(path))
        print(f'python aria.py run "{path}"')
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        p.error(str(e))

if __name__ == '__main__':
    main()
