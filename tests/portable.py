"""Round-trip an existing local pack. Use a temporary directory and no network."""
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aria import Aria, ROOT
from bundle import inspect, select
from pack import pack

def check(old, new):
    before, after = inspect(old), inspect(new)
    assert after.tokenizer_size and not before.tokenizer_size
    assert (after.mode,after.family,after.capacity) == (before.mode,before.family,before.capacity)
    with old.open('rb') as a, new.open('rb') as b:
        # Only words 12..14 and the tokenizer trailer may differ.
        assert a.read(48) == b.read(48)
        a.seek(60)
        b.seek(60)
        while block := a.read(4<<20):
            assert block == b.read(len(block))
    for kw in [dict(mode='bf16' if after.mode!='bf16' else 'q4'), dict(context=after.capacity+1)]:
        try:
            select(pack_file=new, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(kw)
    gemma = after.family == 'gemma3'
    prompt = 'A cidade de São Paulo é' if gemma else 'The capital of France is'
    with Aria(old) as engine:
        expected = engine.generate(prompt,129,False)['ids']
    with patch('tokenizers.Tokenizer.from_file',side_effect=AssertionError), Aria(new) as engine:
        engine.generate(prompt,17,False)
        runs = [engine.generate(prompt,129,False) for _ in range(7 if gemma else 5)]
        assert all(r['ids']==expected for r in runs)
        print('PASS',after.family,after.mode,len(runs),'runs, 129 IDs identical, median tok/s',
              statistics.median(r['decode_tps'] for r in runs),flush=True)

if __name__ == '__main__':
    src = Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        check(src, Path(sys.argv[2]).resolve())
    else:
        with tempfile.TemporaryDirectory(dir=ROOT/'build') as tmp:
            check(src,pack(src,output=Path(tmp)/'portable model.aria'))
