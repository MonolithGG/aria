"""Read banked v2 pack layouts and select portable .aria packs without mapping weights."""
from pathlib import Path
from dataclasses import dataclass
import struct
from models_spec import ROOT, get_spec, resolve_model, detect_family
from thinking import CAPABILITY_JSON_OFFSET, CAPABILITY_JSON_LIMIT, decode_capability_json, decode_flags

MODES = {4:'q4', 8:'q8', 12:'mixed', 16:'bf16'}
FAMILIES = {0:'gemma3', 1:'qwen3_5', 2:'pascal'}
MAGIC = 0x41495241
LIMIT = 128 << 20

@dataclass(frozen=True)
class Bundle:
    path: Path
    family: str
    mode: str
    capacity: int
    weights: int
    tokenizer_size: int
    variant: str = ''
    vocab: int = 0
    memory: int = 0
    chat: bool = False
    thinking: dict | None = None

    def tokenizer(self, folder=None):
        from tokenizers import Tokenizer
        if self.tokenizer_size:
            with self.path.open('rb') as f:
                f.seek(self.weights)
                return Tokenizer.from_buffer(f.read(self.tokenizer_size))
        source = (folder or get_spec(self.family).DEFAULT) / 'tokenizer.json'
        if not source.is_file():
            raise ValueError(f'Pack needs {source}. Supply --model FOLDER or repack it.')
        return Tokenizer.from_file(str(source))

    def __str__(self):
        cap = self.thinking or {}
        if cap.get('supported'):
            modes = '/'.join(cap.get('modes', []))
            thinking = f' thinking={modes} (default {cap.get("default")})'
        else:
            thinking = ' thinking=no'
        return (f'{self.family} {self.variant}  {self.mode} ctx={self.capacity} portable v2 '
                f'chat={"yes" if self.chat else "no"}{thinking} '
                f'VRAM >= {self.memory/2**30:.2f} GiB  {self.path}')

def inspect(path):
    path = Path(path).expanduser().resolve()
    def require(ok):
        if not ok:
            raise ValueError(f'Invalid, truncated or unsupported Aria pack: {path}')
    with path.open('rb') as f:
        size = path.stat().st_size
        raw = f.read(2048)
        require(len(raw) == 2048)
        h = struct.unpack('<512I', raw)
        require(h[6] == MAGIC and h[0] in MODES)
        if h[12] != 2:
            raise ValueError(f'Legacy v1 pack is no longer supported; repack from local weights: {path}')
        require(h[10] in FAMILIES)
        require(h[15] in (0, 1, 2))
        family = FAMILIES[h[10]]
        from models_spec.profiles import gemma, qwen, pascal
        profiles = (qwen if h[10] == 1 else pascal if h[10] == 2 else gemma).SHAPES
        name = next((k for k, x in profiles.items()
                     if x[0] == h[16] and x[2] == h[18] and (x[7] if h[10] else 0) == h[27]), None)
        end = h[25] + (h[26] << 32)
        index = h[23] + (h[24] << 32)
        require(name and 0 < h[13] <= get_spec(family).CAPACITY and 0 < h[14] <= LIMIT)
        require(h[17] in ((248320,) if h[10] == 1 else (49152,) if h[10] == 2 else (262144, 262208)))
        require(size == end + h[14] and 2048 < index and end == index + 4 * (h[20] + 19 * h[21]))
        require(0 < h[20] <= 8192 and 0 < h[22] < h[21] <= 100000 and 800000 <= h[19] <= 0x1fffffff)
        if h[15] == 2:
            chat = True
        elif h[15] == 1:
            chat = False
        else:
            # Legacy packs without capability metadata: infer from the pack name.
            lname = path.name.lower()
            chat = (any(tag in lname for tag in ('-it', '_it', 'instruct', 'chat'))
                    or (family == 'qwen3_5' and 'base' not in lname))
        thinking = None
        cap_len = h[29]
        if 0 < cap_len <= CAPABILITY_JSON_LIMIT:
            thinking = decode_capability_json(raw[CAPABILITY_JSON_OFFSET:CAPABILITY_JSON_OFFSET + cap_len])
        if thinking is None:
            thinking = decode_flags(h[28], family, chat)
        return Bundle(path, family, MODES[h[0]], h[13], end, h[14], name, h[17],
                      index - 2048 + 4 * (h[19] + h[13] + 17), chat=chat, thinking=thinking)

def available():
    for root in (ROOT / 'models', ROOT / 'cache'):
        if not root.is_dir():
            continue
        for p in sorted(root.glob('*.aria')):
            try:
                yield inspect(p)
            except (ValueError, OSError):
                continue

def select(model=None, mode=None, context=None, pack_file=None):
    source = resolve_model(model) if model is not None else None
    folder = source if source and source.is_dir() else None
    path = pack_file or (source if source and source.suffix.lower() == '.aria' else None)
    family = detect_family(folder) if folder else None
    if path:
        item = inspect(path)
        if family and item.family != family:
            raise ValueError('Model family does not match the pack.')
    else:
        if folder and folder.resolve() != get_spec(family).DEFAULT.resolve():
            raise ValueError('Use python aria.py pack FOLDER first, then pass the resulting .aria path.')
        if source and not folder:
            raise ValueError(f'Model not found: {source}')
        family = family or 'gemma3'
        matches = [p for p in available() if p.family == family and p.mode == (mode or 'mixed')
                   and (context is None or context <= p.capacity)]
        if not matches:
            raise ValueError(f'No matching v2 {family} pack. Use python aria.py pack FOLDER or python aria.py list.')
        item = max(matches, key=lambda p: (p.capacity, bool(p.tokenizer_size)))
    if mode and mode != item.mode:
        raise ValueError(f'Pack is {item.mode}, not {mode}. Omit --mode to detect it.')
    if context is not None and not 1 <= context <= item.capacity:
        raise ValueError(f'Context must be in 1..{item.capacity} for this pack.')
    return item, folder
