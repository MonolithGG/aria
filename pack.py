"""Convert a local model directory into a portable banked v2 Aria pack."""
import argparse, json, os, struct, tempfile
from pathlib import Path
from tokenizers import Tokenizer
from models_spec.profiles import profile, write_graph
from bundle import inspect, MODES, LIMIT
from models_spec import ROOT, resolve_model, detect_family, get_spec
from thinking import (detect_template_thinking, default_capability, encode_flags,
                      encode_capability_json, no_thinking, CAPABILITY_JSON_OFFSET)

def detect_chat(src, tokenizer=None):
    """Detect whether the local tokenizer carries a chat template."""
    candidates = [src / 'tokenizer_config.json']
    if tokenizer:
        candidates.append(Path(tokenizer).parent / 'tokenizer_config.json')
    for path in candidates:
        if not path.is_file():
            continue
        try:
            cfg = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        if 'chat_template' in cfg:
            return bool(cfg.get('chat_template'))
    name = src.name.lower()
    return any(tag in name for tag in ('-it', '_it', 'instruct', '-chat', '_chat'))

def detect_thinking(src, tokenizer=None, family=None, chat=True):
    """Detect thinking capability from the model's chat template files."""
    if not chat:
        return no_thinking()
    roots = [src]
    if tokenizer:
        roots.append(Path(tokenizer).parent)
    seen = set()
    for root in roots:
        for rel in ('tokenizer_config.json', 'chat_template.jinja', 'chat_template.j2', 'chat_template.txt'):
            path = root / rel
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen:
                continue
            seen.add(key)
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding='utf8')
            except OSError:
                continue
            if rel == 'tokenizer_config.json':
                try:
                    cfg = json.loads(text)
                except ValueError:
                    continue
                template = cfg.get('chat_template')
                if isinstance(template, list):
                    template = '\n'.join(str(item.get('template', '')) for item in template if isinstance(item, dict))
                if template:
                    return detect_template_thinking(template)
            else:
                if text.strip():
                    return detect_template_thinking(text)
    return default_capability(family, chat)

def pack(source, mode=None, capacity=None, output=None, tokenizer=None, force=False, chat=None):
    src = resolve_model(source)
    if src.suffix.lower() == '.aria':
        raise ValueError('v1/legacy packs are no longer supported; pack from the local weights folder instead.')
    if not src.is_dir():
        raise ValueError(f'Model folder not found: {src}')
    family = detect_family(src)
    spec = get_spec(family)
    mode = mode or 'mixed'
    cap = min(4096 if src.name == '27B' else 8192, spec.CAPACITY) if capacity is None else capacity
    if mode not in MODES.values() or not 1 <= cap <= spec.CAPACITY:
        raise ValueError('Invalid precision or context size.')
    module, name, cfg = profile(src, spec.ARCH_ID)
    tok = Path(tokenizer) if tokenizer else src / 'tokenizer.json'
    if not 0 < tok.stat().st_size <= LIMIT:
        raise ValueError('Invalid tokenizer size.')
    data = tok.read_bytes()
    Tokenizer.from_buffer(data)
    chat_capable = detect_chat(src, tokenizer) if chat is None else bool(chat)
    thinking_cap = detect_thinking(src, tokenizer, family, chat_capable)
    thinking_flags = encode_flags(thinking_cap)
    thinking_json = encode_capability_json(thinking_cap)
    suffix = '' if cap == spec.CAPACITY else f'-ctx{cap}'
    dst = Path(output) if output else ROOT / 'models' / f'{src.name}-{mode}{suffix}.aria'
    dst = dst.expanduser().resolve()
    if dst.suffix.lower() != '.aria' or dst == src:
        raise ValueError('Choose a separate .aria output file.')
    if dst.exists() and not force:
        raise FileExistsError(f'{dst} already exists. Use --force to replace it.')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp) / 'weights.aria'
        write_graph(src, work, cfg, mode, cap, spec.ARCH_ID, module)
        with work.open('r+b') as f:
            f.seek(48)
            # Words 12-15: format version, context, tokenizer bytes, chat capability (1=base, 2=chat).
            f.write(struct.pack('<IIII', 2, cap, len(data), 2 if chat_capable else 1))
            # Word 28: thinking capability flags (0 = legacy inference by family).
            # Word 29: byte length of the capability JSON stored at offset 128.
            f.seek(28 * 4)
            f.write(struct.pack('<II', thinking_flags, len(thinking_json)))
            if thinking_json:
                f.seek(CAPABILITY_JSON_OFFSET)
                f.write(thinking_json)
            f.seek(0, os.SEEK_END)
            f.write(data)
        info = inspect(work)
        if (info.family, info.capacity, info.mode, info.chat) != (family, cap, mode, chat_capable):
            raise ValueError('Pack verification failed.')
        if force:
            work.replace(dst)
        else:
            work.rename(dst)
    return dst

def main():
    p = argparse.ArgumentParser(prog='aria pack', description=__doc__)
    p.add_argument('source', help='Local model folder')
    p.add_argument('-o','--output')
    p.add_argument('-q','--mode',choices=MODES.values())
    p.add_argument('-c','--context',type=int)
    p.add_argument('--tokenizer',help='Local tokenizer.json override')
    p.add_argument('--force',action='store_true')
    chat = p.add_mutually_exclusive_group()
    chat.add_argument('--chat', dest='chat', action='store_true', help='Mark the pack as chat-capable (default: auto from tokenizer_config.json)')
    chat.add_argument('--no-chat', dest='chat', action='store_false', help='Mark the pack as completion-only / base model')
    p.set_defaults(chat=None)
    a = p.parse_args()
    try:
        path = pack(a.source,a.mode,a.context,a.output,a.tokenizer,a.force,a.chat)
        print(inspect(path))
        print(f'python aria.py run "{path}"')
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        p.error(str(e))

if __name__ == '__main__':
    main()
