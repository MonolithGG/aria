"""Read the GPU bank layout without mapping weights. Portable v1 adds a tokenizer trailer."""
from pathlib import Path
from dataclasses import dataclass
import struct
from models_spec import ROOT, get_spec, resolve_model, detect_family

MODES = {4:'q4', 8:'q8', 12:'mixed', 16:'bf16'}
FAMILIES = {0:'gemma3', 1:'qwen3_5'}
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

    def tokenizer(self, folder=None):
        from tokenizers import Tokenizer
        if self.tokenizer_size:
            with self.path.open('rb') as f:
                f.seek(self.weights)
                return Tokenizer.from_buffer(f.read(self.tokenizer_size))
        source = (folder or get_spec(self.family).DEFAULT) / 'tokenizer.json'
        if not source.is_file():
            raise ValueError(f'Legacy pack needs {source}. Supply --model FOLDER or convert it with pack.')
        return Tokenizer.from_file(str(source))

    def __str__(self):
        if self.variant:
            return (f'{self.family} {self.variant}  {self.mode} ctx={self.capacity} portable v2 '
                    f'VRAM >= {self.memory/2**30:.2f} GiB  {self.path}')
        kind = 'portable v1' if self.tokenizer_size else 'legacy'
        return f'{self.family:8} {self.mode:5} ctx={self.capacity:<5} {kind:12} {self.path}'

def inspect(path):
    path = Path(path).expanduser().resolve()
    def require(ok):
        if not ok:
            raise ValueError(f'Invalid, truncated or unsupported Aria pack: {path}')
    def header(offset):
        f.seek(offset)
        raw = f.read(2048)
        require(len(raw) == 2048)
        h = struct.unpack('<512I', raw)
        require(h[6] == MAGIC and h[0] in MODES)
        return h
    with path.open('rb') as f:
        size = path.stat().st_size
        h = header(0)
        require(h[10] in FAMILIES)
        family = FAMILIES[h[10]]
        if h[12] == 2:
            from models_spec.profiles import gemma,qwen
            profiles = (qwen if h[10] else gemma).SHAPES
            name = next((k for k,x in profiles.items() if x[0]==h[16] and x[2]==h[18] and (x[7] if h[10] else 0)==h[27]),None)
            end = h[25]+(h[26]<<32)
            index = h[23]+(h[24]<<32)
            require(name and 0<h[13]<=get_spec(family).CAPACITY and 0<h[14]<=LIMIT)
            require(h[17] in ((248320,) if h[10] else (262144,262208)))
            require(size == end+h[14] and 2048<index and end==index+4*(h[20]+19*h[21]))
            require(0<h[20]<=8192 and 0<h[22]<h[21]<=100000 and 800000<=h[19]<=0x1fffffff)
            return Bundle(path,family,MODES[h[0]],h[13],end,h[14],name,h[17],index-2048+4*(h[19]+h[13]+17))
        if family == 'gemma3':
            end = h[7]*4
            span = h[5]-h[4]
            require(512 <= h[4] and h[5]+span == h[32] < h[7] and span % 256 == 0)
            cap = span//256
        else:
            require(h[11] == 3)
            end = 2048
            for i in (16,20,24):
                start = h[i] + (h[i+1]<<32)
                words = h[i+2]
                require(start == end and 512 <= words <= 0x3ffffffc)
                b = header(start)
                require(b[7] == words and b[0] == h[0])
                end += words*4
                if i == 16:
                    span = b[10]-b[4]
                    require(512 <= b[4] < b[10] < words and span % 64 == 0)
                    cap = span//64
        require(1 <= cap <= get_spec(family).CAPACITY)
        version, declared, length = h[12:15]
        require((version == 0 and not length) or
                (version == 1 and declared == cap and 0 < length <= LIMIT))
        require(size == end + length)
        return Bundle(path, family, MODES[h[0]], cap, end, length)

def available():
    for root in (ROOT/'models', ROOT/'cache'):
        for p in sorted(root.glob('*.aria')):
            try:
                yield inspect(p)
            except (ValueError, OSError):
                continue

def select(model=None, mode=None, context=None, pack_file=None):
    source = resolve_model(model) if model is not None else None
    folder = source if source and source.is_dir() else None
    path = pack_file or (source if source and source.suffix.lower()=='.aria' else None)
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
        matches = [p for p in available() if not p.variant and p.family == family and p.mode == (mode or 'mixed')
                   and (context is None or context <= p.capacity)]
        if not matches:
            raise ValueError(f'No matching {family} pack. Use python aria.py pack FOLDER or python aria.py list.')
        item = max(matches, key=lambda p: (p.capacity, bool(p.tokenizer_size)))
    if mode and mode != item.mode:
        raise ValueError(f'Pack is {item.mode}, not {mode}. Omit --mode to detect it.')
    if context is not None and not 1 <= context <= item.capacity:
        raise ValueError(f'Context must be in 1..{item.capacity} for this pack.')
    return item, folder
