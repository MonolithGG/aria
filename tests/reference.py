"""Independent FP32 reference using Transformers' Gemma implementation on CPU."""
from pathlib import Path
import sys,json,os
os.environ['HF_HUB_OFFLINE']='1'
from tokenizers import Tokenizer
import torch
from transformers import Gemma3ForCausalLM
root=Path(__file__).resolve().parents[1]
p=root/'models/gemma-3-270m'
out=root/'output'
out.mkdir(exist_ok=True)
torch.set_num_threads(6)
torch.set_grad_enabled(False)
t=Tokenizer.from_file(str(p/'tokenizer.json'))
model=Gemma3ForCausalLM.from_pretrained(str(p),torch_dtype=torch.float32,local_files_only=True,attn_implementation='eager').eval()
tests=['The capital of France is','Once upon a time, there was a','A cidade de São Paulo é','The sequence of numbers is 1, 2, 3, 4,','In a distant galaxy, ' * 110]
results=[]
for i,s in enumerate(tests):
    ids=t.encode(s).ids
    x=torch.tensor([ids])
    past=None
    generated=[]
    for j in range(12 if i<4 else 3):
        r=model(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1)
        past=r.past_key_values
        scores=r.logits[0,-1]
        if j==0: scores.numpy().tofile(out/f'ref-{i}.bin')
        x=scores.argmax().reshape(1,1)
        generated.append(int(x.item()))
    print(len(ids),generated,t.decode(generated),flush=True)
    results.append(dict(prompt=s,ids=ids,generated=generated))
    (out/'reference.json').write_text(json.dumps(results,ensure_ascii=True))
