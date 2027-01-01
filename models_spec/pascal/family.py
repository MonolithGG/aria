"""Pascal Mini (aspas_rlm_v11): dense prelude, twice-looped sparse core, dense coda."""
import numpy as np
from ..shared.graph import H, N, T, Q, K, V, ATT, F, U, Z, ROUTE, EXPERT, bits, fp

# hidden, dense FFN, logical layers, Q heads, KV heads, head dim, linear V heads, experts, top k
SHAPES = {
    'mini': (1536, 4096, 12, 12, 4, 128, 0, 34, 2),
}
D = 1536
VOCAB = 49152
NH = 12
NK = 4
HD = 128
EXPERTS = 34
TOP = 2
ROUTED_FF = 1408
SHARED_FF = 768
DENSE_FF = 4096
WINDOW = 2048
THETA = 500000.0
H0 = Z

_DEFAULT = {
    'name': 'pascal-mini-1.2b', 'architecture': 'aspas_rlm_v11',
    'vocab_size': VOCAB, 'hidden_size': D,
    'num_prelude_layers': 2, 'num_recurrent_layers': 4, 'num_coda_layers': 2,
    'default_num_loops': 2, 'experimental_max_loops': 6,
    'num_attention_heads': NH, 'num_key_value_heads': NK, 'head_dim': HD,
    'num_routed_experts': EXPERTS, 'num_shared_experts': 1, 'experts_per_token': TOP,
    'expert_intermediate_size': ROUTED_FF, 'shared_expert_intermediate_size': SHARED_FF,
    'dense_intermediate_size': DENSE_FF, 'activation': 'swiglu', 'normalization': 'rmsnorm',
    'rms_norm_eps': 1e-6, 'max_position_embeddings': 32768, 'position_encoding': 'rope',
    'rope_theta': THETA, 'sliding_window': WINDOW,
    'global_attention_layers': [1, 7],
    'global_attention_logical_layers': [1, 5, 9, 11],
    'tie_word_embeddings': True, 'attention_bias': False, 'mlp_bias': False,
    'dtype': 'float32', 'router_dtype': 'float32',
    'recurrence_alpha_init': 1.0, 'recurrence_alpha_init_later': 1.0,
    'recurrence_alpha_mode': 'learned', 'loop_conditioning': 'embedding',
    'recurrence_injection': 'add', 'recurrent_state_init': 'zeros',
    'router_norm_topk': True, 'disable_shared_expert': False,
    'disable_routed_experts': False, 'share_recurrent_weights': True,
    'dense_core': False, 'random_router': False,
    'sharing': {'routed_experts': 'tied', 'shared_experts': 'tied',
                'attention': 'tied', 'router': 'untied', 'normalization': 'tied'},
    'vision': {'enabled': False}, 'jepa': {'enabled': False},
}

def default_config():
    c = dict(_DEFAULT)
    c['sharing'] = dict(c['sharing'])
    c['vision'] = dict(c['vision'])
    c['jepa'] = dict(c['jepa'])
    return normalize_config(c)

def normalize_config(raw):
    if raw.get('architecture') != 'aspas_rlm_v11':
        raise ValueError('Unsupported Pascal architecture')
    c = raw.get('text_config', raw).copy()
    expected = {
        'vocab_size': VOCAB, 'hidden_size': D, 'num_prelude_layers': 2,
        'num_recurrent_layers': 4, 'num_coda_layers': 2, 'default_num_loops': 2,
        'num_attention_heads': NH, 'num_key_value_heads': NK, 'head_dim': HD,
        'num_routed_experts': EXPERTS, 'num_shared_experts': 1,
        'experts_per_token': TOP, 'expert_intermediate_size': ROUTED_FF,
        'shared_expert_intermediate_size': SHARED_FF, 'dense_intermediate_size': DENSE_FF,
        'activation': 'swiglu', 'normalization': 'rmsnorm', 'rms_norm_eps': 1e-6,
        'position_encoding': 'rope', 'rope_theta': THETA, 'sliding_window': WINDOW,
        'attention_bias': False, 'mlp_bias': False, 'router_norm_topk': True,
        'recurrence_alpha_mode': 'learned', 'loop_conditioning': 'embedding',
        'recurrence_injection': 'add', 'recurrent_state_init': 'zeros',
        'disable_shared_expert': False, 'disable_routed_experts': False,
        'share_recurrent_weights': True, 'dense_core': False, 'random_router': False,
    }
    for key, value in expected.items():
        if c.get(key) != value:
            raise ValueError(f'Unsupported Pascal {key}: {c.get(key)!r}')
    if c.get('tie_word_embeddings', True) is not True:
        raise ValueError('Unsupported Pascal untied embeddings')
    if c.get('experimental_max_loops', 6) < 2:
        raise ValueError('Unsupported Pascal loop allocation')
    if c.get('max_position_embeddings', 32768) < 32768:
        raise ValueError('Unsupported Pascal position limit')
    if c.get('global_attention_logical_layers', [1, 5, 9, 11]) != [1, 5, 9, 11]:
        raise ValueError('Unsupported Pascal attention schedule')
    sharing = c.get('sharing', {})
    if sharing and sharing != _DEFAULT['sharing']:
        raise ValueError('Unsupported Pascal weight sharing')
    if (c.get('vision') or {}).get('enabled', False) or (c.get('jepa') or {}).get('enabled', False):
        raise ValueError('Pascal vision/JEPA are unsupported')
    c['num_hidden_layers'] = c['num_prelude_layers'] + c['num_recurrent_layers'] * c['default_num_loops'] + c['num_coda_layers']
    c['num_experts'] = c['num_routed_experts']
    c['num_experts_per_tok'] = c['experts_per_token']
    c['moe_intermediate_size'] = c['expert_intermediate_size']
    c['intermediate_size'] = c['dense_intermediate_size']
    c['tie_word_embeddings'] = True
    return c

def _attention(g, key, local, cache=None):
    d, nh, nk, hd = D, NH, NK, HD
    qrows, kvrows = nh * hd, nk * hd
    cq = cache + '.qkv' if cache else None
    if cq is not None and cq in g._mcache:
        g.matrix_split(None, [Q, K, V], N, cache=cq)
    else:
        qw = g.source.read(key + '.q_proj.weight', qrows, d)
        kw = g.source.read(key + '.k_proj.weight', kvrows, d)
        vw = g.source.read(key + '.v_proj.weight', kvrows, d)
        g.matrix_split([qw, kw, vw], [Q, K, V], N, cache=cq)
    tkey, tdata = g._rope_table(THETA, hd)
    bank, table_off = g._shared(tkey, tdata)
    state = g.state
    win = min(g.cap, WINDOW) if local else g.cap
    ring = win + 8
    # Pascal has no q/k norm: p[0] is unused, p[5]=2 selects the SKIP_NORM rope pipeline.
    g.op('rope', nh + nk, 0, nh, nk, hd, hd, 2, state, ring, table_off, 1, bank=bank)
    parts = 12
    g.op('attention', nh * parts, nh, nk, hd, 0, state, win, parts, bits(hd ** -0.5), ring)
    g.op('merge', nh, hd, 0, parts)
    co = cache + '.o' if cache else None
    if co is not None and co in g._mcache:
        g.matrix(None, ATT, T, cache=co)
    else:
        ow = g.source.read(key + '.o_proj.weight', d, qrows)
        g.matrix(ow, ATT, T, cache=co)
    g.state += 2 * kvrows * ring

def _dense_ffn(g, key, width, output, cache=None):
    cu = cache + '.up' if cache else None
    cd = cache + '.down' if cache else None
    if cu is not None and cu in g._mcache:
        g.matrix_up(None, None, N, F, 1, cache=cu)
        g.matrix(None, F, output, cache=cd)
        return
    gu = g.source.read(key + '.gate_up.weight', 2 * width, D)
    gate, up = gu[:width], gu[width:]
    down = g.source.read(key + '.down.weight', D, width)
    g.matrix_up(gate, up, N, F, 1, cache=cu)
    g.matrix(down, F, output, cache=cd)

def _experts(g, block, pass_id, cache_prefix):
    key = f'core.blocks.{block}.ffn'
    router = key + '.router' if pass_id == 0 else f'core.pass_params.0.{block}.router'
    rw = g.source.read(router + '.weight', EXPERTS, D)
    g.matrix(rw, N, ROUTE, prec=16)
    g.op('route', 1, EXPERTS, TOP)
    _dense_ffn(g, key + '.shared', SHARED_FF, T, cache=cache_prefix + '.shared')
    cg = cache_prefix + '.gateup'
    if cg in g._mcache:
        g.matrix_up_expert(None, None, N, F, 0, TOP, ROUTED_FF, 1, cache=cg)
    else:
        if g.sizing:
            gate = np.broadcast_to(np.uint16(0), (EXPERTS, ROUTED_FF, D))
            up = np.broadcast_to(np.uint16(0), (EXPERTS, ROUTED_FF, D))
        else:
            w = g.source.read(key + '.experts.w_gate_up', EXPERTS, D, 2 * ROUTED_FF)
            wt = np.ascontiguousarray(w.transpose(0, 2, 1))
            gate, up = wt[:, :ROUTED_FF, :], wt[:, ROUTED_FF:, :]
        g.matrix_up_expert(gate, up, N, F, 0, TOP, ROUTED_FF, 1, cache=cg)
    cd = cache_prefix + '.down'
    if cd in g._mcache:
        g.matrix_down_mix(None, F, T, 0, TOP, cache=cd)
    else:
        if g.sizing:
            wd = np.broadcast_to(np.uint16(0), (EXPERTS, D, ROUTED_FF))
        else:
            w = g.source.read(key + '.experts.w_down', EXPERTS, ROUTED_FF, D)
            wd = np.ascontiguousarray(w.transpose(0, 2, 1))
        g.matrix_down_mix(wd, F, T, 0, TOP, cache=cd)

def _reinject(g, pass_id):
    norm_w = g._norm_weight('core.blocks.0.attn_norm')
    alpha_raw = g.source.read('core.alpha', 6)
    e_raw = g.source.read('core.loop_embed', 6, D)
    alpha = fp(alpha_raw)[pass_id] if not g.sizing else 0.0
    e = fp(e_raw)[pass_id] if not g.sizing else np.zeros(D, dtype='f4')
    bank, off = g.weight_data([norm_w, e])
    g.op('reinject', 1, off, D, T, H, H0, N, bits(float(alpha)), 0 if pass_id == 0 else 1, bank=bank)

def _core_block(g, block, pass_id, local, cache_prefix):
    key = f'core.blocks.{block}'
    _attention(g, key + '.attn', local, cache=cache_prefix + '.attn')
    g.norm_add(key + '.ffn_norm', T, H, N)
    _experts(g, block, pass_id, cache_prefix)

def layer(g, i):
    if i == 0:
        _attention(g, 'prelude.0.attn', True)
        g.norm_add('prelude.0.ffn_norm', T, H, N)
        _dense_ffn(g, 'prelude.0.ffn', DENSE_FF, T)
        g.norm_add('prelude.1.attn_norm', T, H, N)
    elif i == 1:
        _attention(g, 'prelude.1.attn', False)
        g.norm_add('prelude.1.ffn_norm', T, H, N)
        _dense_ffn(g, 'prelude.1.ffn', DENSE_FF, T)
        _reinject(g, 0)
    elif i < 6:
        b = i - 2
        _core_block(g, b, 0, b != 3, f'core.{b}')
        if b < 3:
            g.norm_add(f'core.blocks.{b+1}.attn_norm', T, H, N)
    elif i < 10:
        b = i - 6
        if b == 0:
            _reinject(g, 1)
        _core_block(g, b, 1, b != 3, f'core.{b}')
        if b < 3:
            g.norm_add(f'core.blocks.{b+1}.attn_norm', T, H, N)
        else:
            g.norm_add('coda.0.attn_norm', T, H, N)
    elif i == 10:
        _attention(g, 'coda.0.attn', True)
        g.norm_add('coda.0.ffn_norm', T, H, N)
        _dense_ffn(g, 'coda.0.ffn', DENSE_FF, T)
        g.norm_add('coda.1.attn_norm', T, H, N)
    elif i == 11:
        _attention(g, 'coda.1.attn', False)
        g.norm_add('coda.1.ffn_norm', T, H, N)
        _dense_ffn(g, 'coda.1.ffn', DENSE_FF, T)
        g.norm_add('final_norm', T, H, N)
        g.final_norm_done = True
    else:
        raise ValueError('Invalid Pascal layer index')

layer.fused_input_norm = 'prelude.0.attn_norm'
