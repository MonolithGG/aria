"""Qwen3.5-2B BF16 safetensors -> 3-bank aligned GPU buffers (text backbone only)."""
from pathlib import Path
import hashlib, json, os
import numpy as np
from . import ROOT

FAMILY = 'qwen3_5'
ARCH_ID = 1
VOCAB = 248320
CAPACITY = 16384
BOS_ID = None
EOS_IDS = (248044, 248046)
DEFAULT = ROOT / 'models/qwen3.5-2b'
REPO_URL = 'https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/'
FILES = [
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'model.safetensors-00001-of-00001.safetensors',
]

def default_params(mode: str):
    # [IN_PROJ, OUT_PROJ, GATE_UP, DOWN, VOCAB, ATTN_SPLITS, BATCH]
    if mode == 'bf16':
        return [64, 64, 64, 64, 64, 4, 8]
    return [64, 64, 64, 64, 32, 4, 16]

def download(path: Path = DEFAULT):
    import urllib.request
    path.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = path / name
        if not dst.is_file():
            tmp = dst.with_suffix('.download')
            print(f'Downloading Qwen3.5-2B/{name}...', flush=True)
            urllib.request.urlretrieve(REPO_URL + name, tmp)
            tmp.replace(dst)

def _find_safetensors(folder: Path) -> Path:
    for name in ['model.safetensors-00001-of-00001.safetensors', 'model.safetensors']:
        p = folder / name
        if p.is_file():
            return p
    raise FileNotFoundError(f'No safetensors file found in {folder}')

def _expand_bf16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)

def pack(folder: Path = DEFAULT, mode: str = 'mixed', capacity: int = CAPACITY) -> Path:
    folder = Path(folder)
    if not (1 <= capacity <= CAPACITY):
        raise ValueError(f'Context ({capacity}) must be between 1 and {CAPACITY} for Qwen3.5-2B.')
    raw_cfg = json.loads((folder / 'config.json').read_text(encoding='utf8'))
    cfg = raw_cfg.get('text_config', raw_cfg)
    for key, want in dict(
        hidden_size=2048, intermediate_size=6144, num_hidden_layers=24,
        num_attention_heads=8, num_key_value_heads=2, head_dim=256,
        vocab_size=248320, linear_conv_kernel_dim=4,
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=16,
    ).items():
        if cfg.get(key) != want:
            raise ValueError(f'Unexpected Qwen3.5-2B config: {key}={cfg.get(key)} (expected {want})')
    expected_layers = (['linear_attention'] * 3 + ['full_attention']) * 6
    if cfg.get('layer_types', expected_layers) != expected_layers:
        raise ValueError('Unsupported Qwen3.5 layer_types schedule')

    source = _find_safetensors(folder)
    tag = hashlib.sha256(f'{source.resolve()}:{source.stat().st_mtime_ns}:{source.stat().st_size}:qwen35v2'.encode()).hexdigest()[:16]
    if mode != 'bf16':
        tag += 'r'
    if capacity != CAPACITY:
        tag += f'c{capacity}'
    out = ROOT / 'cache' / f'{tag}-{mode}.aria'
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)

    raw = np.memmap(source, mode='r', dtype='u1')
    hdr_len = int.from_bytes(raw[:8], 'little')
    if hdr_len > 16 << 20:
        raise ValueError('Invalid safetensors header')
    meta = json.loads(raw[8:8 + hdr_len].tobytes())
    prefix = 'model.language_model.' if 'model.language_model.embed_tokens.weight' in meta else 'model.'

    def tensor(key: str, shape, dtype='BF16'):
        desc = meta[prefix + key]
        a, b = desc['data_offsets']
        item = 2 if dtype == 'BF16' else 4
        if desc['dtype'] != dtype or desc['shape'] != list(shape) or a < 0 or b - a != np.prod(shape) * item or b + hdr_len + 8 > raw.size:
            raise ValueError(f'Invalid {dtype} tensor {key}: got {desc["dtype"]} {desc["shape"]}')
        view_dt = '<u2' if dtype == 'BF16' else '<f4'
        return raw[8 + hdr_len + a:8 + hdr_len + b].view(view_dt).reshape(shape)

    def write_bank(f, build_fn):
        start_pos = f.tell()
        assert start_pos % 16 == 0
        header = np.zeros(512, dtype='<u4')
        header.tofile(f)
        def store(arr):
            arr = np.ascontiguousarray(arr)
            nbytes = arr.nbytes
            pad = (16 - (nbytes % 16)) % 16
            if (f.tell() - start_pos) % 16:
                raise RuntimeError('unaligned block')
            off = (f.tell() - start_pos) // 4
            arr.tofile(f)
            if pad:
                f.write(b'\x00' * pad)
            return off
        def matrix(index, arr_bf16, bits, channels=None):
            header[index] = (f.tell() - start_pos) // 4
            if bits == 16:
                store(arr_bf16)
                return
            scales = []
            for s in range(0, len(arr_bf16), 4096):
                vals = _expand_bf16(arr_bf16[s:s + 4096])
                if channels is not None:
                    vals = vals / channels
                if bits == 4 and index != 1:
                    vals = vals.reshape(-1, 64)
                peak = np.maximum(np.abs(vals).max(axis=1), np.float32(1e-15))
                scales.append(peak)
                if bits == 8:
                    store((np.rint(vals * (127.0 / peak)[:, None]).clip(-127, 127) + 128).astype('u1'))
                else:
                    q = (np.rint(vals * (7.0 / peak)[:, None]).clip(-7, 7) + 8).astype('u1')
                    q = q.reshape(-1, 8)
                    store(q[:, :4] | (q[:, 4:] << 4))
            header[index + 1] = store(np.concatenate(scales).astype('<f4'))
        build_fn(header, store, matrix)
        end_pos = f.tell()
        words = (end_pos - start_pos) // 4
        header[7] = words
        f.seek(start_pos)
        header.tofile(f)
        f.seek(end_pos)
        return start_pos // 4, words

    bits_code = {'bf16': 16, 'q8': 8, 'q4': 4, 'mixed': 12}[mode]
    fbits = 8 if bits_code == 12 else bits_code

    # Precompute partial RoPE (rotary_dim=64, theta=10_000_000) -> [capacity, 64] (cos[32], sin[32])
    inv = 1.0 / (np.float32(1e7) ** (np.arange(0, 64, 2, dtype='f4') / 64.0))
    angle = np.arange(capacity, dtype='f4')[:, None] * inv
    rope_table = np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype('<f4')

    embed = tensor('embed_tokens.weight', (VOCAB, 2048))
    final_norm = (_expand_bf16(tensor('norm.weight', (2048,))) + 1.0).astype('<f4')
    layer0_norm = (_expand_bf16(tensor('layers.0.input_layernorm.weight', (2048,))) + 1.0).astype('<f4')

    channels = None
    if bits_code != 16:
        channels = np.sqrt(np.mean(_expand_bf16(embed[::16]) ** 2, axis=0)).clip(min=1e-8).astype('<f4')
        final_norm = (final_norm * channels).astype('<f4')

    temp = out.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        # Top-level 512-word file header describing the 3 banks
        top = np.zeros(512, dtype='<u4')
        top[0] = bits_code
        top[6] = 0x41495241
        top[10] = ARCH_ID
        top[11] = 3  # bank count
        top.tofile(f)

        # Bank 0: embed_tokens, lm_head, final_norm, rope_table, layer0 input_layernorm
        def build_bank0(h, store, matrix):
            h[0] = bits_code
            h[6] = 0x41495241
            if bits_code == 16:
                matrix(1, embed, 16)
                h[8] = h[1]
            else:
                h[8] = store(embed)
                matrix(1, embed, 4 if bits_code == 12 else bits_code, channels)
                h[9] = store((1.0 / channels).astype('<f4'))
            h[3] = store(final_norm)
            h[4] = store(rope_table)
            h[10] = store(layer0_norm)

        # Bank 1 (layers 0..11) and Bank 2 (layers 12..23)
        def make_layer_bank(start_layer: int, end_layer: int):
            def build_bank(h, store, matrix):
                h[0] = bits_code
                h[6] = 0x41495241
                rope_off = store(rope_table)
                for layer in range(start_layer, end_layer):
                    local = layer - start_layer
                    base = 32 + 24 * local
                    is_full = (layer % 4 == 3)
                    in_norm = (_expand_bf16(tensor(f'layers.{layer}.input_layernorm.weight', (2048,))) + 1.0).astype('<f4')
                    post_norm = (_expand_bf16(tensor(f'layers.{layer}.post_attention_layernorm.weight', (2048,))) + 1.0).astype('<f4')
                    if layer + 1 < 24:
                        next_norm = (_expand_bf16(tensor(f'layers.{layer + 1}.input_layernorm.weight', (2048,))) + 1.0).astype('<f4')
                    else:
                        next_norm = final_norm
                    h[base + 0] = store(in_norm)
                    h[base + 1] = store(post_norm)
                    h[base + 2] = store(next_norm)

                    if not is_full:
                        conv_w = _expand_bf16(tensor(f'layers.{layer}.linear_attn.conv1d.weight', (6144, 1, 4))).reshape(6144, 4).astype('<f4')
                        a_log = tensor(f'layers.{layer}.linear_attn.A_log', (16,), dtype='F32').astype('<f4')
                        dt_bias = _expand_bf16(tensor(f'layers.{layer}.linear_attn.dt_bias', (16,))).astype('<f4')
                        g_norm = tensor(f'layers.{layer}.linear_attn.norm.weight', (128,), dtype='F32').astype('<f4')
                        h[base + 3] = store(conv_w)
                        h[base + 4] = store(a_log)
                        h[base + 5] = store(dt_bias)
                        h[base + 6] = store(g_norm)

                        # Fused [QKV(6144), Z(2048), B(16), A(16), pad(32)] = [8256, 2048]
                        qkv = tensor(f'layers.{layer}.linear_attn.in_proj_qkv.weight', (6144, 2048))
                        z = tensor(f'layers.{layer}.linear_attn.in_proj_z.weight', (2048, 2048))
                        b = tensor(f'layers.{layer}.linear_attn.in_proj_b.weight', (16, 2048))
                        a = tensor(f'layers.{layer}.linear_attn.in_proj_a.weight', (16, 2048))
                        pad = np.zeros((32, 2048), dtype='<u2')
                        in_proj = np.concatenate([qkv, z, b, a, pad], axis=0)
                        matrix(base + 8, in_proj, fbits)
                        matrix(base + 10, tensor(f'layers.{layer}.linear_attn.out_proj.weight', (2048, 2048)), fbits)
                    else:
                        q_norm = (_expand_bf16(tensor(f'layers.{layer}.self_attn.q_norm.weight', (256,))) + 1.0).astype('<f4')
                        k_norm = (_expand_bf16(tensor(f'layers.{layer}.self_attn.k_norm.weight', (256,))) + 1.0).astype('<f4')
                        h[base + 3] = store(q_norm)
                        h[base + 4] = store(k_norm)
                        h[base + 5] = rope_off

                        # De-interleave q_proj [8, 2, 256, 2048] -> Q[2048, 2048] and Gate[2048, 2048]
                        qg = tensor(f'layers.{layer}.self_attn.q_proj.weight', (4096, 2048)).reshape(8, 2, 256, 2048)
                        q_w = qg[:, 0, :, :].reshape(2048, 2048)
                        gate_w = qg[:, 1, :, :].reshape(2048, 2048)
                        k_w = tensor(f'layers.{layer}.self_attn.k_proj.weight', (512, 2048))
                        v_w = tensor(f'layers.{layer}.self_attn.v_proj.weight', (512, 2048))
                        in_proj = np.concatenate([q_w, k_w, v_w, gate_w], axis=0)  # [5120, 2048]
                        matrix(base + 8, in_proj, fbits)
                        matrix(base + 10, tensor(f'layers.{layer}.self_attn.o_proj.weight', (2048, 2048)), fbits)

                    # Fused SwiGLU gate_proj + up_proj [12288, 2048] and down_proj [2048, 6144]
                    mlp_gate = tensor(f'layers.{layer}.mlp.gate_proj.weight', (6144, 2048))
                    mlp_up = tensor(f'layers.{layer}.mlp.up_proj.weight', (6144, 2048))
                    matrix(base + 12, np.concatenate([mlp_gate, mlp_up], axis=0), fbits)
                    matrix(base + 14, tensor(f'layers.{layer}.mlp.down_proj.weight', (2048, 6144)), fbits)
            return build_bank

        b0_off, b0_len = write_bank(f, build_bank0)
        b1_off, b1_len = write_bank(f, make_layer_bank(0, 12))
        b2_off, b2_len = write_bank(f, make_layer_bank(12, 24))

        # Store 64-bit byte offsets/word counts in top[16..]
        for idx, (off_w, len_w) in enumerate([(b0_off, b0_len), (b1_off, b1_len), (b2_off, b2_len)]):
            off_b = off_w * 4
            top[16 + idx * 4 + 0] = off_b & 0xffffffff
            top[16 + idx * 4 + 1] = (off_b >> 32) & 0xffffffff
            top[16 + idx * 4 + 2] = len_w
            top[16 + idx * 4 + 3] = 0
        f.seek(0)
        top.tofile(f)

    temp.replace(out)
    return out
