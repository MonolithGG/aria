# Qwen3.5-2B targets
targets = [(s, s, {}) for s in ['norm', 'conv1d', 'deltanet', 'rope', 'attention', 'merge', 'max', 'advance']]
targets += [('final', 'max', {'FINAL': 1}), ('rerank', 'rerank', {'BITS': 16}), ('copy_state', 'copy_state', {'RAW': 1})]
for bits in [16, 8, 4]:
    if bits == 16:
        targets.append((f'embed{bits}', 'norm', dict(BITS=bits, EMBED=1)))
    for kind, width in enumerate([2048, 2048, 2048, 6144, 2048]):
        for lanes in ([4, 8, 16, 32, 64] if kind == 4 else [8, 16, 32, 64]):
            if kind < 4:
                targets.append((f'prefill{kind}_{bits}_{lanes}', 'prefill', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
            targets.append((f'mv{kind}_{bits}_{lanes}', 'mv', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
