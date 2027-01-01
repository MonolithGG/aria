"""Validate Pascal Mini GPU packs against an independent CPU reference."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from aria import Aria, ROOT
from bundle import available

def compare(label, gpu, logits):
    d = gpu - logits
    cos = (gpu * logits).sum() / np.sqrt((gpu * gpu).sum() * (logits * logits).sum())
    top, rtop = int(gpu.argmax()), int(logits.argmax())
    print(label, 'maxabs', round(float(abs(d).max()), 5), 'mean', round(float(abs(d).mean()), 5),
          'cos', round(float(cos), 8), 'top', top, rtop, flush=True)
    assert top == rtop and cos > 0.9999 and abs(d).max() < 0.5

def main():
    prompt = ('A diversidade linguística do Brasil é enorme e a língua portuguesa '
              'é falada por milhões de pessoas em todo o mundo.')
    pack = ROOT / 'models/pascal-mini-base-bf16-ctx8192.aria'
    out = ROOT / 'output/pascal_gpu.bin'
    with Aria(pack) as ai:
        ids = ai.tokenizer.encode(prompt, add_special_tokens=False).ids
        r = ai.generate(ids, 1, False, str(out))
        gpu = np.fromfile(out, 'f4')
        print('GPU bf16 prompt', len(ids), 'first_ms', round(r['first_ms'], 2), flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    import pascal_reference as ref
    W = ref.load_weights(bf16=False)
    with torch.inference_mode():
        logits = ref.forward(ids, W)[-1].numpy()
    compare('fp32-ref', gpu, logits)
    del logits
    for k in list(W.keys()):
        u = W[k].view(torch.int32)
        u = u & ~0xffff
        W[k] = u.view(torch.float32)
    with torch.inference_mode():
        logits = ref.forward(ids, W)[-1].numpy()
    compare('bf16-ref', gpu, logits)
    del W, logits
    for item in available():
        if item.family != 'pascal': continue
        with Aria(item.path) as ai:
            p = 'A diversidade linguística do Brasil'
            ids2 = ai.tokenizer.encode(p).ids
            a = ai.generate(ids2, 12, False)
            b = ai.generate(ids2, 12, False)
            assert a['ids'] == b['ids'] and len(a['ids']) == 12
            print('pack', item.mode, item.capacity, 'ok', a['ids'][:5], flush=True)

if __name__ == '__main__':
    main()
