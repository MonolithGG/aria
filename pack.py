"""Unified model packer entry point for Aria (Gemma 3, Qwen3.5, and future models)."""
from pathlib import Path
from models_spec import ROOT, DEFAULT, resolve_model, detect_family, get_spec

def download(folder=DEFAULT):
    path = resolve_model(folder)
    family = detect_family(path)
    return get_spec(family).download(path)

def pack(folder=DEFAULT, mode='bf16') -> Path:
    path = resolve_model(folder)
    family = detect_family(path)
    return get_spec(family).pack(path, mode)

if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    model = DEFAULT
    if '--model' in args:
        i = args.index('--model')
        model = resolve_model(args[i + 1])
        del args[i:i + 2]
    for a in args:
        if a == 'download':
            download(model)
        else:
            print(pack(model, a), flush=True)
