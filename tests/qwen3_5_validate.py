"""Independent FP32 CPU reference validation for Qwen3.5-2B against Aria GPU."""
from pathlib import Path
import json, math, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aria import Aria, ROOT

MODEL_DIR = ROOT / 'models/qwen3.5-2b'
OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)

def load_safetensors(path: Path):
    raw = np.memmap(path, mode='r', dtype='u1')
    hdr_len = int.from_bytes(raw[:8], 'little')
    meta = json.loads(raw[8:8 + hdr_len].tobytes())
    prefix = 'model.language_model.' if 'model.language_model.embed_tokens.weight' in meta else 'model.'
    def get(key: str) -> torch.Tensor:
        d = meta[prefix + key]
        a, b = d['data_offsets']
        buf = raw[8 + hdr_len + a:8 + hdr_len + b]
        if d['dtype'] == 'BF16':
            u32 = buf.view('<u2').astype(np.uint32) << 16
            return torch.from_numpy(u32.view(np.float32).reshape(d['shape']).copy())
        return torch.from_numpy(buf.view('<f4').reshape(d['shape']).copy())
    return get

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)

def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

@torch.no_grad()
def cpu_forward(ids: list[int]) -> torch.Tensor:
    get = load_safetensors(MODEL_DIR / 'model.safetensors-00001-of-00001.safetensors')
    seq = len(ids)
    embed = get('embed_tokens.weight')
    h = embed[torch.tensor(ids, dtype=torch.long)]  # [seq, 2048]

    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    pos = torch.arange(seq, dtype=torch.float32)[:, None] * inv
    cos = torch.cat([pos.cos(), pos.cos()], dim=-1)  # [seq, 64]
    sin = torch.cat([pos.sin(), pos.sin()], dim=-1)

    for layer in range(24):
        residual = h
        x = rms_norm(h, get(f'layers.{layer}.input_layernorm.weight'))
        if layer % 4 != 3:
            qkv = F.linear(x, get(f'layers.{layer}.linear_attn.in_proj_qkv.weight'))  # [seq, 6144]
            z = F.linear(x, get(f'layers.{layer}.linear_attn.in_proj_z.weight')).view(seq, 16, 128)
            b = F.linear(x, get(f'layers.{layer}.linear_attn.in_proj_b.weight'))  # [seq, 16]
            a = F.linear(x, get(f'layers.{layer}.linear_attn.in_proj_a.weight'))  # [seq, 16]
            conv_w = get(f'layers.{layer}.linear_attn.conv1d.weight')  # [6144, 1, 4]
            qkv_t = qkv.transpose(0, 1).unsqueeze(0)  # [1, 6144, seq]
            qkv_c = F.conv1d(qkv_t, conv_w, padding=3, groups=6144)[:, :, :seq]
            qkv_c = F.silu(qkv_c.squeeze(0).transpose(0, 1))
            q, k, v = torch.split(qkv_c, [2048, 2048, 2048], dim=-1)
            q = l2norm(q.view(seq, 16, 128)) / math.sqrt(128.0)
            k = l2norm(k.view(seq, 16, 128))
            v = v.view(seq, 16, 128)
            beta = torch.sigmoid(b)
            a_log = get(f'layers.{layer}.linear_attn.A_log')
            dt_bias = get(f'layers.{layer}.linear_attn.dt_bias')
            g = -a_log.exp() * F.softplus(a + dt_bias)
            S = torch.zeros(16, 128, 128, dtype=torch.float32)
            out = torch.zeros(seq, 16, 128, dtype=torch.float32)
            for t in range(seq):
                S = S * g[t].exp()[:, None, None]
                kv_mem = (S * k[t, :, :, None]).sum(dim=-2)
                delta = (v[t] - kv_mem) * beta[t, :, None]
                S = S + k[t, :, :, None] * delta[:, None, :]
                out[t] = (S * q[t, :, :, None]).sum(dim=-2)
            gn_w = get(f'layers.{layer}.linear_attn.norm.weight')
            out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gn_w * F.silu(z)
            h = residual + F.linear(out.reshape(seq, 2048), get(f'layers.{layer}.linear_attn.out_proj.weight'))
        else:
            qg = F.linear(x, get(f'layers.{layer}.self_attn.q_proj.weight')).view(seq, 8, 512)
            q, gate = qg[..., :256], qg[..., 256:]
            k = F.linear(x, get(f'layers.{layer}.self_attn.k_proj.weight')).view(seq, 2, 256)
            v = F.linear(x, get(f'layers.{layer}.self_attn.v_proj.weight')).view(seq, 2, 256)
            q = rms_norm(q, get(f'layers.{layer}.self_attn.q_norm.weight'))
            k = rms_norm(k, get(f'layers.{layer}.self_attn.k_norm.weight'))
            def rot(u):
                u_r, u_p = u[..., :64], u[..., 64:]
                u1, u2 = u_r[..., :32], u_r[..., 32:]
                rh = torch.cat([-u2, u1], dim=-1)
                return torch.cat([u_r * cos[:, None, :] + rh * sin[:, None, :], u_p], dim=-1)
            q, k = rot(q), rot(k)
            k_rep = k.repeat_interleave(4, dim=1)
            v_rep = v.repeat_interleave(4, dim=1)
            scores = torch.einsum('shd,thd->hst', q, k_rep) / 16.0
            mask = torch.triu(torch.full((seq, seq), float('-inf')), diagonal=1)
            attn = torch.softmax(scores + mask, dim=-1)
            out = torch.einsum('hst,thd->shd', attn, v_rep) * torch.sigmoid(gate)
            h = residual + F.linear(out.reshape(seq, 2048), get(f'layers.{layer}.self_attn.o_proj.weight'))
        residual = h
        x = rms_norm(h, get(f'layers.{layer}.post_attention_layernorm.weight'))
        ff = F.silu(F.linear(x, get(f'layers.{layer}.mlp.gate_proj.weight'))) * F.linear(x, get(f'layers.{layer}.mlp.up_proj.weight'))
        h = residual + F.linear(ff, get(f'layers.{layer}.mlp.down_proj.weight'))

    h = rms_norm(h[-1:], get('norm.weight'))
    return F.linear(h, embed)[0].numpy()

def main():
    prompt = 'The capital of France is'
    import tempfile
    from pack import pack
    with tempfile.TemporaryDirectory(dir=ROOT / 'build') as tmp:
        path = Path(tmp) / 'qwen-bf16.aria'
        pack(MODEL_DIR, 'bf16', 512, path)
        with Aria(path) as ai:
            ids = ai.tokenizer.encode(prompt).ids
            r = ai.generate(ids, 8, stop=False, dump=str(OUT / 'qwen_gpu.bin'))
            gpu_logits = np.fromfile(OUT / 'qwen_gpu.bin', 'f4').astype('f8')
    ref_logits = cpu_forward(ids).astype('f8')
    err = np.abs(ref_logits - gpu_logits)
    cos = float((ref_logits * gpu_logits).sum() / np.sqrt((ref_logits ** 2).sum() * (gpu_logits ** 2).sum()))
    top_ref = int(ref_logits.argmax())
    top_gpu = int(gpu_logits.argmax())
    print(f'Qwen3.5-2B BF16 vs CPU FP32 | prompt={len(ids)} tok | top1 ref={top_ref} gpu={top_gpu} match={top_ref == top_gpu}')
    print(f'max_abs={err.max():.6f} mean_abs={err.mean():.6f} cosine={cos:.8f}')
    assert top_ref == top_gpu and err.max() < 0.01 and cos > 0.99999, 'Validation failed!'
    print('PASS Qwen3.5-2B numerical validation')

if __name__ == '__main__':
    main()
