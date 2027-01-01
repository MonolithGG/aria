"""Independent FP32/BF16-rounded CPU reference for Pascal Mini (aspas_rlm_v11)."""
import json, math, struct
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/pascal-mini-base'

def load_weights(bf16=False):
    p = MODEL / 'model.safetensors'
    with p.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        meta = json.loads(f.read(n))
    base = 8 + n
    mm = np.memmap(p, mode='r', dtype='u1', offset=base)
    W = {}
    for k, d in meta.items():
        if k == '__metadata__': continue
        a, b = d['data_offsets']
        assert d['dtype'] == 'F32'
        W[k] = torch.from_numpy(np.frombuffer(mm[a:b], dtype='<f4').reshape(d['shape']).copy())
    if bf16:
        for k in list(W.keys()):
            u = W[k].view(torch.int32)
            u = u & ~0xffff
            W[k] = u.view(torch.float32)
    return W

def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w

def split_gu(t):
    return t.chunk(2, dim=-1)

def rope(x, pos, theta=500000.0):
    T, H, D = x.shape
    inv = theta ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)
    ang = pos[:, None].float() * inv[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    a, b = x[..., :D//2], x[..., D//2:]
    return torch.cat([a*cos - b*sin, b*cos + a*sin], dim=-1)

def attention(x, W, k, local):
    T = x.shape[0]
    q = F.linear(x, W[k+'.attn.q_proj.weight']).reshape(T, 12, 128)
    kk = F.linear(x, W[k+'.attn.k_proj.weight']).reshape(T, 4, 128)
    vv = F.linear(x, W[k+'.attn.v_proj.weight']).reshape(T, 4, 128)
    pos = torch.arange(T, dtype=torch.int64)
    q, kk = rope(q, pos), rope(kk, pos)
    idx = torch.arange(T)
    mask = idx[None, :] <= idx[:, None]
    if local:
        mask = mask & (idx[None, :] >= idx[:, None] - 2047)
    kk = kk.repeat_interleave(3, dim=1)
    vv = vv.repeat_interleave(3, dim=1)
    scores = torch.einsum('thd,shd->hts', q, kk) / math.sqrt(128)
    probs = torch.softmax(scores.masked_fill(~mask[None], float('-inf')), dim=-1)
    out = torch.einsum('hts,shd->thd', probs, vv).reshape(T, 1536)
    return F.linear(out, W[k+'.attn.o_proj.weight'])

def dense(x, W, k):
    g, u = split_gu(F.linear(x, W[k+'.ffn.gate_up.weight']))
    return F.linear(F.silu(g) * u, W[k+'.ffn.down.weight'])

def moe(x, W, k, router):
    T = x.shape[0]
    p = torch.softmax(F.linear(x, W[router]), dim=-1)
    topv, topi = torch.topk(p, 2, dim=-1)
    w = topv / topv.sum(-1, keepdim=True)
    g, u = split_gu(F.linear(x, W[k+'.ffn.shared.gate_up.weight']))
    out = F.linear(F.silu(g) * u, W[k+'.ffn.shared.down.weight'])
    gu_w = W[k+'.ffn.experts.w_gate_up']
    dn_w = W[k+'.ffn.experts.w_down']
    for t in range(T):
        xt = x[t:t+1]
        for j in range(2):
            e = int(topi[t, j])
            gg, uu = split_gu(xt @ gu_w[e])
            out[t:t+1] += w[t, j] * ((F.silu(gg) * uu) @ dn_w[e])
    return out

def block_dense(x, W, k, local):
    y = x + attention(rms(x, W[k+'.attn_norm.weight']), W, k, local)
    return y + dense(rms(y, W[k+'.ffn_norm.weight']), W, k)

def block_core(x, W, k, router, local):
    y = x + attention(rms(x, W[k+'.attn_norm.weight']), W, k, local)
    return y + moe(rms(y, W[k+'.ffn_norm.weight']), W, k, router)

def forward(ids, W):
    ids = torch.tensor(ids, dtype=torch.long)
    h = W['embed.weight'][ids]
    h = block_dense(h, W, 'prelude.0', True)
    h = block_dense(h, W, 'prelude.1', False)
    h0 = h
    h = torch.zeros_like(h0)
    for r in range(2):
        h = h + float(W['core.alpha'][r]) * h0 + W['core.loop_embed'][r]
        for i in range(4):
            k = f'core.blocks.{i}'
            router = (k + '.ffn.router.weight') if r == 0 else f'core.pass_params.0.{i}.router.weight'
            h = block_core(h, W, k, router, i != 3)
    h = block_dense(h, W, 'coda.0', True)
    h = block_dense(h, W, 'coda.1', False)
    return rms(h, W['final_norm.weight']) @ W['embed.weight'].T
