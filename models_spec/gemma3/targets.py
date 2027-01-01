# Gemma 3 270M targets
targets = [(s, s, {}) for s in ['norm', 'rope', 'attention', 'merge', 'max', 'advance']]
targets += [('final', 'max', {'FINAL': 1}), ('rerank', 'rerank', {'BITS': 16})]
for bits in [16, 8, 4]:
    if bits == 16:
        targets.append((f'embed{bits}', 'norm', dict(BITS=bits, EMBED=1)))
    for kind, width in enumerate([640, 1024, 640, 2048, 640]):
        for lanes in ([4, 8, 16, 32, 64] if kind == 4 else [8, 16, 32, 64]):
            if kind < 4:
                targets.append((f'prefill{kind}_{bits}_{lanes}', 'prefill', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
            targets.append((f'mv{kind}_{bits}_{lanes}', 'mv', dict(BITS=bits, KIND=kind, WIDTH=width, LANES=lanes)))
