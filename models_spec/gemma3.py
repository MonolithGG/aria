"""Gemma 3 270M BF16 safetensors -> aligned GPU buffers. No model code is executed."""
from pathlib import Path
import hashlib, json, os
import numpy as np
from . import ROOT

FAMILY = 'gemma3'
ARCH_ID = 0
VOCAB = 262144
CAPACITY = 32768
BOS_ID = 2
EOS_IDS = (1,)
DEFAULT = ROOT / 'models/gemma-3-270m'
REV = 'edcf1fe394ee1168e7c5538afd104cfb1f7947e6'
FILES = {
    'config.json': '7944b2cf8a011545b92c9158afef2cb681b076cace2e78eab350ec604a50ad82',
    'model.safetensors': 'abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5',
    'tokenizer.json': '4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795',
}

def default_params(mode: str):
    return [32, 64, 32, 64, 32, 8, 16] if mode in ('bf16', 'q4') else [32, 64, 32, 64, 16, 8, 8]

def sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def download(path: Path = DEFAULT):
    import urllib.request
    path.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        dst = path / name
        if not dst.is_file():
            tmp = dst.with_suffix('.download')
            urllib.request.urlretrieve(f'https://huggingface.co/unsloth/gemma-3-270m/resolve/{REV}/{name}', tmp)
            if sha(tmp) != digest:
                raise ValueError(f'Hash mismatch: {name}')
            tmp.replace(dst)
        if sha(dst) != digest:
            raise ValueError(f'Unexpected file: {dst}')

def pack(folder: Path = DEFAULT, mode: str = 'bf16', capacity: int = CAPACITY) -> Path:
    folder = Path(folder)
    if not (1 <= capacity <= CAPACITY):
        raise ValueError(f'Context ({capacity}) must be between 1 and {CAPACITY} for Gemma 3 270M.')
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf8'))
    for key, want in dict(
        hidden_size=640, num_attention_heads=4, num_key_value_heads=1,
        num_hidden_layers=18, head_dim=256, intermediate_size=2048,
        sliding_window=512, vocab_size=262144, query_pre_attn_scalar=256,
        rope_theta=1000000, rope_local_base_freq=10000, rms_norm_eps=1e-6,
        hidden_activation='gelu_pytorch_tanh', bos_token_id=2, eos_token_id=1,
    ).items():
        if cfg.get(key) != want:
            raise ValueError(f'Unexpected Gemma config: {key}')
    expected = (['sliding_attention'] * 5 + ['full_attention']) * 3
    if cfg.get('layer_types', expected) != expected:
        raise ValueError('Unsupported layer schedule')
    source = folder / 'model.safetensors'
    tag = hashlib.sha256(f'{source.resolve()}:{source.stat().st_mtime_ns}:{source.stat().st_size}:v3'.encode()).hexdigest()[:16]
    if mode != 'bf16':
        tag += 'r'
    if capacity != CAPACITY:
        tag += f'c{capacity}'
    out = ROOT / 'cache' / f'{tag}-{mode}.aria'
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    raw = np.memmap(source, mode='r', dtype='u1')
    size = int.from_bytes(raw[:8], 'little')
    if size > 8 << 20:
        raise ValueError('Invalid tensor header')
    meta = json.loads(raw[8:8 + size].tobytes())
    def tensor(key, shape):
        desc = meta['model.' + key + '.weight']
        a, b = desc['data_offsets']
        if desc['dtype'] != 'BF16' or desc['shape'] != list(shape) or a < 0 or b - a != np.prod(shape) * 2 or b + size + 8 > raw.size:
            raise ValueError('Invalid BF16 tensor ' + key)
        return raw[8 + size + a:8 + size + b].view('<u2').reshape(shape)
    def expand(x):
        return (x.astype(np.uint32) << 16).view(np.float32)
    temp = out.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        header = np.zeros(512, dtype='<u4')
        header[0] = {'bf16': 16, 'q8': 8, 'q4': 4, 'mixed': 12}[mode]
        header[6] = 0x41495241
        header[10] = ARCH_ID
        header.tofile(f)
        def store(arr):
            if f.tell() % 16:
                raise RuntimeError('unaligned block')
            offset = f.tell() // 4
            np.ascontiguousarray(arr).tofile(f)
            return offset
        def matrix(index, arr, bits, channels=None):
            header[index] = f.tell() // 4
            if bits == 16:
                store(arr)
                return
            scales = []
            for start in range(0, len(arr), 4096):
                values = expand(arr[start:start + 4096])
                if channels is not None:
                    values /= channels
                if bits == 4 and index != 1:
                    values = values.reshape(-1, 64)
                peak = np.maximum(np.abs(values).max(axis=1), np.float32(1e-15))
                scales.append(peak)
                if bits == 8:
                    store((np.rint(values * (127 / peak)[:, None]).clip(-127, 127) + 128).astype('u1'))
                else:
                    q = (np.rint(values * (7 / peak)[:, None]).clip(-7, 7) + 8).astype('u1')
                    q = q.reshape(-1, 8)
                    store(q[:, :4] | (q[:, 4:] << 4))
            header[index + 1] = store(np.concatenate(scales))
        bits = int(header[0])
        embed = tensor('embed_tokens', (262144, 640))
        final_norm = expand(tensor('norm', (640,))) + 1
        if bits == 16:
            matrix(1, embed, 16)
            header[8] = header[1]
        else:
            header[8] = store(embed)
            channels = np.sqrt(np.mean(expand(embed[::16]) ** 2, axis=0)).clip(min=1.e-8)
            matrix(1, embed, 4 if bits == 12 else bits, channels)
            final_norm *= channels
            header[9] = store(1 / channels)
        header[3] = store(final_norm)
        for i, theta in enumerate([1.e4, 1.e6]):
            inv = 1 / (np.float32(theta) ** (np.arange(128, dtype='f4') / 128))
            angle = np.arange(capacity, dtype='f4')[:, None] * inv
            header[4 + i] = store(np.stack([np.cos(angle), np.sin(angle)], axis=1))
        for layer in range(18):
            base = 32 + 16 * layer
            def read(name, *shape):
                return tensor(f'layers.{layer}.' + name, shape)
            for j, key in enumerate([
                'input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm',
                'post_feedforward_layernorm', 'self_attn.q_norm', 'self_attn.k_norm',
            ]):
                header[base + j] = store(expand(read(key, 640 if j < 4 else 256)) + 1)
            fbits = 8 if bits == 12 else bits
            qkv = np.concatenate([read('self_attn.' + q + '_proj', 1024 if q == 'q' else 256, 640) for q in 'qkv'])
            matrix(base + 6, qkv, fbits)
            matrix(base + 8, read('self_attn.o_proj', 640, 1024), fbits)
            gate = np.concatenate([read('mlp.' + p + '_proj', 2048, 640) for p in ['gate', 'up']])
            matrix(base + 10, gate, fbits)
            matrix(base + 12, read('mlp.down_proj', 640, 2048), fbits)
        header[7] = f.tell() // 4
        f.seek(0)
        header.tofile(f)
    temp.replace(out)
    return out
