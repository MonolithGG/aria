"""Aria multi-model text frontend, persistent subprocess API, and OpenAI server CLI."""
from pathlib import Path
import argparse, os, random, subprocess, sys, json, statistics

if __name__ == '__main__':
    venv = Path(__file__).resolve().parent / '.venv'
    python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        sys.exit(subprocess.call([python, '-X', 'utf8', __file__, *sys.argv[1:]]))

from models_spec import ROOT, get_spec, ENGINE
from bundle import available, inspect, select

class Aria:
    def __init__(self, model=None, mode=None, params=None, exe=ENGINE, rerank=True,
                 context=None, max_output_tokens=None, pack_file=None, batch=None, chat=None):
        item, folder = select(model, mode, context, pack_file)
        self.model = item.path
        self.family = item.family
        self.spec = get_spec(self.family)
        self.vocab = item.vocab or self.spec.VOCAB
        self.chat = item.chat if chat is None else bool(chat)
        self.thinking = dict(item.thinking or {'supported': False, 'modes': [], 'default': None, 'efforts': [], 'preserve': False})
        self.eos = (1,106) if self.chat and item.family=="gemma3" else self.spec.EOS_IDS
        self.context = item.capacity if context is None else context
        mode = item.mode
        self.max_output_tokens = None if max_output_tokens is None else int(max_output_tokens)
        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            raise ValueError('Max output tokens must be at least 1.')
        self.tokenizer = item.tokenizer(folder)
        self.params = list(params) if params else list(self.spec.default_params(mode))
        if batch is not None:
            if not 1 <= int(batch) <= 32:
                raise ValueError('Batch must be in 1..32.')
            self.params[6] = int(batch)
        self.mode = mode
        self.pack_file = binary = str(item.path)
        self.rerank = bool(rerank) and mode in ('q8', 'mixed', 'q4')
        use_rerank = self.rerank
        self.p = subprocess.Popen(
            [ROOT / exe, binary, str(self.params[6]), str(int(use_rerank)), str(self.context)],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding='utf8', bufsize=1,
        )
        ready = self.line().split(' ', 2)
        if ready[0] != 'READY':
            raise RuntimeError('Initialization failed')
        self.load_time = float(ready[1])
        self.device = ready[2]

    def line(self):
        msg = self.p.stdout.readline()
        if not msg:
            raise RuntimeError(f'Aria stopped (code {self.p.wait()})')
        return msg.strip()

    def encode(self, prompt) -> list[int]:
        ids = self.tokenizer.encode(prompt).ids if isinstance(prompt, str) else list(prompt)
        bos = getattr(self.spec, 'BOS_ID', None)
        if bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids
        return ids

    def stream_generate(self, prompt, count=None, stop=True, dump='-', rep_penalty=1.0,
                        rep_window=64, temperature=0.0, min_p=0.05, seed=None, stop_strings=None, emit=True):
        if count is None:
            count = self.max_output_tokens or 64
        ids = self.encode(prompt)
        if not ids or any(x < 0 or x >= self.vocab for x in ids) or not (1 <= count <= self.context + 1 - len(ids)):
            raise ValueError(f'Input IDs must be valid and fit within context ({self.context} tokens).')
        if any(c.isspace() for c in str(dump)):
            raise ValueError('Invalid dump path')
        if seed is None:
            seed = random.getrandbits(32) if temperature > 0 else 1
        self.p.stdin.write(
            f"CFG {float(rep_penalty):.6g} {int(rep_window)} {float(temperature):.6g} {float(min_p):.6g} {int(seed) & 0xffffffff}\n"
        )
        self.p.stdin.write(f"{count} {int(stop)} {dump} " + ' '.join(map(str, ids)) + '\n')
        self.p.stdin.flush()

        eos_ids = set(self.eos)
        stops = [s for s in (stop_strings or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)
        tokens = []
        emitted = 0
        stopped_by_str = False
        final_text = ''

        while True:
            fields = self.line().split()
            if fields[0] == 'TOK':
                tokens.extend(map(int, fields[1:]))
                if stopped_by_str or not emit:
                    continue
                clean_toks = [t for t in tokens if not (stop and t in eos_ids)]
                text = self.tokenizer.decode(clean_toks, skip_special_tokens=False)
                if stops:
                    cut = -1
                    for s in stops:
                        idx = text.find(s)
                        if idx != -1 and (cut == -1 or idx < cut):
                            cut = idx
                    if cut != -1:
                        final_text = text[:cut]
                        if cut > emitted:
                            yield ('delta', final_text[emitted:cut])
                            emitted = cut
                        stopped_by_str = True
                        continue
                if text.endswith('\ufffd'):
                    continue
                safe_end = max(emitted, len(text) - max_stop_len) if max_stop_len > 1 else len(text)
                if safe_end > emitted:
                    yield ('delta', text[emitted:safe_end])
                    emitted = safe_end
            elif fields[0] == 'DONE':
                _, n, m, first, secs = fields
                if int(n) != len(ids) or int(m) != len(tokens):
                    raise RuntimeError('Invalid response')
                hit_eos = stop and bool(tokens) and (tokens[-1] in eos_ids)
                if not stopped_by_str:
                    clean_toks = [t for t in tokens if not (stop and t in eos_ids)]
                    final_text = self.tokenizer.decode(clean_toks, skip_special_tokens=False)
                    if stops:
                        cut = -1
                        for s in stops:
                            idx = final_text.find(s)
                            if idx != -1 and (cut == -1 or idx < cut):
                                cut = idx
                        if cut != -1:
                            final_text = final_text[:cut]
                            stopped_by_str = True
                    if len(final_text) > emitted:
                        yield ('delta', final_text[emitted:])
                        emitted = len(final_text)
                finish_reason = 'stop' if (hit_eos or stopped_by_str) else 'length'
                yield ('done', dict(
                    ids=tokens, text=final_text, prompt=len(ids), count=len(tokens),
                    finish_reason=finish_reason,
                    first_ms=float(first) * 1000, prompt_tps=len(ids) / float(first),
                    decode_tps=(len(tokens) - 1) / max(float(secs), 1e-12), decode_ms=float(secs) * 1000,
                ))
                return
            else:
                raise RuntimeError('Invalid engine response')

    def generate(self, prompt, count=None, stop=True, dump='-', stream=False,
                 rep_penalty=1.0, rep_window=64, temperature=0.0, min_p=0.05, seed=None, stop_strings=None,
                 emit=True):
        result = None
        for kind, payload in self.stream_generate(
            prompt, count, stop=stop, dump=dump, rep_penalty=rep_penalty,
            rep_window=rep_window, temperature=temperature, min_p=min_p, seed=seed, stop_strings=stop_strings,
            emit=emit or stream,
        ):
            if kind == 'delta' and stream:
                print(payload, end='', flush=True)
            elif kind == 'done':
                result = payload
        if stream:
            print()
        return result

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write('EXIT\n')
            self.p.stdin.flush()
        self.p.wait(timeout=15)
        self.p.stdin.close()
        self.p.stdout.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

def main():
    args = sys.argv[1:]
    cmd = args[0] if args else ''
    if cmd in ('web', 'chat'):
        from chat_server import main as web_main
        sys.argv = ['chat_server.py', *args[1:]]
        return web_main()
    if cmd == 'profiles':
        from models_spec.profiles import catalog
        return catalog(args[1:])
    if cmd == 'pack':
        from pack import main as pack_main
        del sys.argv[1]
        return pack_main()
    if cmd == 'info':
        if len(args) != 2:
            raise ValueError('Usage: python aria.py info FILE.aria')
        print(inspect(args[1]))
        return
    if not args or cmd in ('list', '--smoke'):
        items = list(available())
        if not items:
            print('No packs found. Run python aria.py pack FOLDER -q mixed or python aria.py run FILE.aria')
            return
        if cmd != '--smoke':
            for i, item in enumerate(items, 1):
                print(f'{i:2}  {item}')
            if cmd == 'list':
                return
            choice = input('Select a pack (Enter to exit) > ').strip()
            if not choice:
                return
            if not choice.isdigit() or not 1 <= int(choice) <= len(items):
                raise ValueError('Invalid selection.')
            args = ['-m', str(items[int(choice)-1].path)]
        else:
            args = ['-m', str(items[0].path), *args[1:]]
    elif cmd in ('run','serve','bench') or cmd.lower().endswith('.aria'):
        if cmd in ('run','serve','bench'):
            args = args[1:]
        if not args or args[0].startswith('-'):
            raise ValueError(f'Usage: python aria.py {cmd} FILE.aria [options]')
        args = ['-m', args[0], *args[1:]]
        if cmd == 'serve':
            args.append('--serve')
        if cmd == 'bench' and '--bench' not in args:
            args += ['--bench','5']
    parser = argparse.ArgumentParser(prog='python aria.py', epilog='Commands: profiles, pack FOLDER, list, info FILE, run FILE, serve FILE [--web], web, bench FILE', description='Aria | Multi-model GPU inference & OpenAI API server with Duna')
    parser.add_argument('prompt', nargs='?')
    parser.add_argument('-m','--model', default=None, help='Model path or alias (gemma3, qwen3.5-2b, pascal-mini-base)')
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--max-output-tokens', type=int, default=None, help='Generation length (overrides --tokens; for --serve, the default when a request omits max_tokens)')
    parser.add_argument('--context', type=int, default=None, help='Context length in tokens (default: model maximum)')
    parser.add_argument('--pack-file', default=None, help='Use a ready .aria pack file instead of packing from safetensors (mode/context must match the pack)')
    parser.add_argument('--mode', type=str.lower, choices=['bf16', 'q8', 'mixed', 'q4'], default=None)
    parser.add_argument('--no-rerank', action='store_true', help='Disable BF16 rerank (default: on for q8/mixed/q4)')
    parser.add_argument('--bench', type=int, default=0, metavar='REPEATS')
    parser.add_argument('--params', type=int, nargs=7)
    parser.add_argument('--batch', type=int, default=None, help='Decode tokens per GPU submission (1..32)')
    parser.add_argument('--temp', type=float, default=None, help='Sampling temperature (default: 0.7; 0 = greedy)')
    parser.add_argument('--rep-penalty', type=float, default=None, help='Repetition penalty (default: 1.15; 1.0 = off)')
    parser.add_argument('--rep-window', type=int, default=64, help='Recent token window for penalty (max 64)')
    parser.add_argument('--min-p', type=float, default=0.05, help='Min-p sampling cutoff (default: 0.05)')
    parser.add_argument('--seed', type=int, default=None, help='RNG seed for reproducible sampling')
    parser.add_argument('--greedy', action='store_true', help='Force pure greedy decoding (argmax)')
    parser.add_argument('--serve', action='store_true', help='Start OpenAI-compatible HTTP API server (/v1/completions; /v1/chat/completions for chat-capable packs)')
    chat = parser.add_mutually_exclusive_group()
    chat.add_argument('--chat', dest='chat', action='store_true', help='Force chat-capable API mode')
    chat.add_argument('--no-chat', dest='chat', action='store_false', help='Force completion-only API mode')
    parser.set_defaults(chat=None)
    parser.add_argument('--host', default='127.0.0.1', help='Server bind host (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=None, help='Server listen port (default: 8000; 8080 with --web)')
    parser.add_argument('--api-key', default=None, help='Optional Bearer API key for --serve')
    parser.add_argument('--no-think', action='store_true', help='Disable thinking/reasoning by default in the chat API (alias for --thinking off)')
    parser.add_argument('--thinking', '--reasoning-effort', dest='thinking', default=None, help='Default thinking mode for the chat API: auto, off, on, minimal, low, medium, high, xhigh, max (model-dependent)')
    preserve = parser.add_mutually_exclusive_group()
    preserve.add_argument('--preserve-thinking', dest='preserve_thinking', action='store_true', help='Preserve historical reasoning content when the chat template supports it')
    preserve.add_argument('--no-preserve-thinking', dest='preserve_thinking', action='store_false', help='Strip historical reasoning content from chat prompts')
    parser.set_defaults(preserve_thinking=None)
    parser.add_argument('--web', action='store_true', help='Serve the integrated Aria web chat UI (same as: python aria.py web)')
    parser.add_argument('--aria-port', type=int, default=8010, help='Internal Aria API port used by the web chat server (default: 8010)')
    parser.add_argument('--db', default=None, help='SQLite database path for the web chat server')
    a = parser.parse_args(args)
    env_web = os.environ.get('ARIA_WEB', '').strip().lower() in ('1', 'true', 'yes', 'on')
    if a.serve and (a.web or env_web):
        from chat_server import main as web_main
        argv = ['chat_server.py', '--host', a.host, '--port', str(a.port or 8080), '--aria-port', str(a.aria_port)]
        if a.model:
            argv += ['--model', a.model]
        if a.db:
            argv += ['--db', a.db]
        sys.argv = argv
        return web_main()
    out_tokens = a.max_output_tokens or a.tokens
    with Aria(a.model, a.mode, a.params, rerank=not a.no_rerank, context=a.context,
              max_output_tokens=a.max_output_tokens, pack_file=a.pack_file, batch=a.batch,
              chat=a.chat) as ai:
        print(f'Aria ({ai.family}) | {ai.device} | {ai.mode} | ctx={ai.context} | rerank={"on" if ai.rerank else "off"} | {ai.load_time:.2f} s to load', file=sys.stderr)
        if a.serve:
            from server import serve
            temp = 0.0 if a.greedy else (0.7 if a.temp is None else a.temp)
            rep = 1.0 if a.greedy else (1.15 if a.rep_penalty is None else a.rep_penalty)
            default_thinking = 'off' if a.no_think else a.thinking
            serve(ai, host=a.host, port=a.port or 8000, api_key=a.api_key,
                  default_thinking=default_thinking, default_temp=temp, default_rep=rep, default_min_p=a.min_p,
                  default_max_tokens=a.max_output_tokens, default_preserve_thinking=a.preserve_thinking)
            return
        if a.bench:
            prompt = a.prompt or 'The capital of France is'
            temp = 0.0 if (a.greedy or a.temp is None) else a.temp
            rep = 1.0 if (a.greedy or a.rep_penalty is None) else a.rep_penalty
            kw = dict(rep_penalty=rep, rep_window=a.rep_window, temperature=temp, min_p=a.min_p, seed=a.seed or 1)
            ai.generate(prompt, 9, stop=False, **kw)
            rows = [ai.generate(prompt, out_tokens, stop=False, **kw) for _ in range(a.bench)]
            print(json.dumps({k: statistics.median(r[k] for r in rows) for k in ['first_ms', 'prompt_tps', 'decode_tps']}))
            return
        temp = 0.0 if a.greedy else (0.7 if a.temp is None else a.temp)
        rep = 1.0 if a.greedy else (1.15 if a.rep_penalty is None else a.rep_penalty)
        while True:
            try:
                prompt = a.prompt if a.prompt is not None else input('Prompt (Enter to exit) > ')
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            print(prompt, end='', flush=True)
            r = ai.generate(prompt, out_tokens, stream=True, rep_penalty=rep, rep_window=a.rep_window,
                            temperature=temp, min_p=a.min_p, seed=a.seed)
            print(f"{r['count']} tokens | first {r['first_ms']:.2f} ms | {r['decode_tps']:.2f} tokens/s", file=sys.stderr)
            if a.prompt is not None:
                break

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f'Aria: {e}')
