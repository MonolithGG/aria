"""Capability-aware OpenAI-compatible HTTP API server for Aria (/v1/completions, /v1/chat/completions, /v1/models)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, sys, threading, time, uuid
from thinking import default_capability, resolve_thinking

def _extract_text(content) -> str:
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                parts.append(str(item.get('text', '')))
        return ''.join(parts)
    return str(content)

def _effort_instructions(effort: str | None) -> str:
    if effort == 'xhigh':
        return 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
    if effort == 'high':
        return 'Reasoning effort is set to high. Think through the task carefully, validate key assumptions, and prioritize correctness and clarity in the final answer.'
    if effort == 'low':
        return 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.'
    if effort == 'minimal':
        return 'Reasoning effort is set to minimal. Keep your thinking to an absolute minimum and answer directly.'
    if effort == 'max':
        return 'Reasoning effort is set to max. Think as thoroughly as possible, explore alternatives, and verify every step before answering.'
    return ''


def _message_reasoning(msg: dict, content: str) -> tuple[str, str]:
    reasoning = msg.get('reasoning_content')
    if reasoning is None:
        reasoning = msg.get('reasoning')
    reasoning = reasoning.strip() if isinstance(reasoning, str) else ''
    if not reasoning and '</think>' in content:
        before, after = content.split('</think>', 1)
        reasoning = before.split('<think>')[-1].strip()
        content = after.lstrip('\r\n')
    return reasoning, content


def format_chat(family: str, messages: list, thinking: dict | None = None, capability: dict | None = None,
                enable_thinking: bool = True) -> tuple[str, list[str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages must be a non-empty list')
    if family == 'qwen3_5':
        cap = capability or default_capability('qwen3_5', True)
        efforts = cap.get('efforts') or []
        if thinking is None:
            if enable_thinking:
                if efforts:
                    mode = cap.get('default') if cap.get('default') not in (None, 'off') else (efforts[len(efforts) // 2] if efforts else 'on')
                else:
                    mode = 'on'
            else:
                mode = 'off'
            thinking = {'mode': mode, 'enabled': mode != 'off',
                        'effort': mode if mode in efforts else None, 'preserve': False}
        mode = str(thinking.get('mode', 'off'))
        enabled = bool(thinking.get('enabled', mode != 'off'))
        preserve = bool(thinking.get('preserve')) if cap.get('preserve') else False
        style_effort = bool(efforts)

        normalized = []
        for msg in messages:
            role = str(msg.get('role', 'user')).strip().lower()
            if role not in ('system', 'user', 'assistant'):
                role = 'user'
            content = _extract_text(msg.get('content', '')).strip()
            reasoning, content = _message_reasoning(msg, content)
            normalized.append({'role': role, 'content': content, 'reasoning': reasoning})

        effort = thinking.get('effort') or mode
        instruction_map = cap.get('instructions') or {}
        instructions = (instruction_map.get(effort) if effort in instruction_map else _effort_instructions(effort)) if (style_effort and enabled) else ''
        if instructions:
            if normalized and normalized[0]['role'] == 'system':
                first = normalized[0]['content']
                normalized[0]['content'] = (instructions + '\n\n' + first) if first else instructions
            else:
                normalized.insert(0, {'role': 'system', 'content': instructions, 'reasoning': ''})

        last_query = max((i for i, item in enumerate(normalized) if item['role'] == 'user'), default=-1)
        out = []
        for idx, item in enumerate(normalized):
            role, content, reasoning = item['role'], item['content'], item['reasoning']
            if role == 'system':
                out.append(f'<|im_start|>system\n{content}<|im_end|>\n')
            elif role == 'user':
                out.append(f'<|im_start|>user\n{content}<|im_end|>\n')
            else:
                include_reasoning = (preserve or idx > last_query) if style_effort else (idx > last_query)
                if include_reasoning:
                    out.append(f'<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n')
                else:
                    out.append(f'<|im_start|>assistant\n{content}<|im_end|>\n')
        out.append('<|im_start|>assistant\n')
        out.append('<think>\n' if enabled else '<think>\n\n</think>\n\n')
        return ''.join(out), ['<|im_end|>', '<|endoftext|>']

    if family == 'gemma3':
        sys_parts = []
        turns = []
        for msg in messages:
            role = str(msg.get('role', 'user')).strip().lower()
            text = _extract_text(msg.get('content', ''))
            if role == 'system':
                sys_parts.append(text)
            else:
                g_role = 'model' if role == 'assistant' else 'user'
                turns.append((g_role, text))
        if sys_parts:
            prefix = '\n'.join(sys_parts).strip() + '\n\n'
            if turns and turns[0][0] == 'user':
                turns[0] = ('user', prefix + turns[0][1])
            else:
                turns.insert(0, ('user', prefix))
        out = [f'<start_of_turn>{r}\n{t}<end_of_turn>\n' for r, t in turns]
        out.append('<start_of_turn>model\n')
        return ''.join(out), ['<end_of_turn>']

    raise ValueError(f'Chat template is not available for family {family!r}; use POST /v1/completions with a text prompt.')

def split_thinking(text: str, start_in_think: bool = False) -> tuple[str | None, str]:
    start = text.find('<think>')
    end = text.find('</think>')
    if start_in_think:
        if end != -1:
            reasoning = text[:end]
            if start != -1 and start < end:
                reasoning = text[start + len('<think>'):end]
            reasoning = reasoning.strip()
            content = text[end + len('</think>'):].lstrip('\r\n')
            return (reasoning or None), content
        reasoning = text[start + len('<think>'):] if start != -1 else text
        return reasoning.strip() or None, ''
    if start != -1 and end != -1 and end > start:
        reasoning = text[start + len('<think>'):end].strip()
        content = text[end + len('</think>'):].lstrip('\r\n')
        return (reasoning or None), content
    if start != -1 and end == -1:
        return text[start + len('<think>'):].strip() or None, ''
    return None, text

class ThinkStreamFilter:
    """Routes <think>...</think> into reasoning_content and strips empty think tags in SSE."""
    def __init__(self, active: bool, start_in_think: bool = False):
        self.active = active
        self.state = 'think' if (active and start_in_think) else ('init' if active else 'content')
        self.buf = ''

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not self.active:
            return [('content', chunk)] if chunk else []
        self.buf += chunk
        out = []
        while self.buf:
            if self.state == 'init':
                s = self.buf.lstrip(' \t\r\n')
                if not s:
                    return out
                if '<think>'.startswith(s):
                    return out  # wait for more chars
                if s.startswith('<think>'):
                    self.buf = s[len('<think>'):].lstrip('\r\n')
                    self.state = 'think'
                    continue
                self.state = 'content'
                out.append(('content', self.buf))
                self.buf = ''
            elif self.state == 'think':
                end = self.buf.find('</think>')
                if end != -1:
                    part = self.buf[:end].rstrip('\r\n')
                    if part:
                        out.append(('reasoning_content', part))
                    self.buf = self.buf[end + len('</think>'):]
                    self.state = 'after_think'
                    continue
                safe = len(self.buf) - len('</think>')
                if safe > 0:
                    part = self.buf[:safe]
                    if part.strip():
                        out.append(('reasoning_content', part))
                    self.buf = self.buf[safe:]
                return out
            elif self.state == 'after_think':
                self.buf = self.buf.lstrip('\r\n')
                if not self.buf:
                    return out
                self.state = 'content'
            else:
                out.append(('content', self.buf))
                self.buf = ''
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        key = 'reasoning_content' if self.state == 'think' else 'content'
        val = self.buf.strip() if self.state in ('init', 'after_think') else self.buf
        self.buf = ''
        return [(key, val)] if val else []

def _parse_stop(stop) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, list):
        return [str(s) for s in stop if s]
    return []

def serve(ai, host: str = '127.0.0.1', port: int = 8000, api_key: str | None = None,
          default_thinking=None, default_temp: float = 0.7, default_rep: float = 1.15,
          default_min_p: float = 0.05, default_max_tokens: int | None = None,
          default_preserve_thinking: bool | None = None):
    lock = threading.Lock()
    created_at = int(time.time())
    model_id = ai.model.name
    context_length = getattr(ai, 'context', ai.spec.CAPACITY)
    chat_capable = bool(getattr(ai, 'chat', False))
    capabilities = ['completions'] + (['chat.completions'] if chat_capable else [])
    endpoints = ['/v1/completions'] + (['/v1/chat/completions'] if chat_capable else [])
    model_kind = 'chat' if chat_capable else 'completion'
    thinking_capability = dict(getattr(ai, 'thinking', None) or default_capability(ai.family, chat_capable))
    if default_max_tokens is None:
        default_max_tokens = getattr(ai, 'max_output_tokens', None)
    default_max = int(default_max_tokens) if default_max_tokens is not None else None
    if default_max is not None and default_max < 1:
        raise ValueError('Default max tokens must be at least 1.')

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            sys.stderr.write(f'[aria-api] {self.address_string()} - {fmt % args}\n')
            sys.stderr.flush()

        def _cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self._cors()
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, code: int, message: str, err_type: str = 'invalid_request_error'):
            self._send_json(code, {'error': {'message': message, 'type': err_type, 'code': code}})

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get('Authorization', '')
            if auth == f'Bearer {api_key}':
                return True
            self._send_error(401, 'Invalid or missing API key.', 'authentication_error')
            return False

        def _read_json(self) -> dict | None:
            try:
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length) if length > 0 else b'{}'
                data = json.loads(raw.decode('utf-8'))
                if not isinstance(data, dict):
                    raise ValueError('JSON body must be an object')
                return data
            except Exception as e:
                self._send_error(400, f'Invalid JSON body: {e}')
                return None

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/health':
                self._send_json(200, {
                    'status': 'ok',
                    'model': model_id,
                    'family': ai.family,
                    'mode': ai.mode,
                    'device': ai.device,
                    'context_length': context_length,
                    'chat': chat_capable,
                    'model_kind': model_kind,
                    'capabilities': capabilities,
                    'endpoints': endpoints,
                    'thinking': thinking_capability,
                })
                return
            if not self._check_auth():
                return
            if path in ('/v1/models', '/models'):
                self._send_json(200, {
                    'object': 'list',
                    'data': [{
                        'id': model_id,
                        'object': 'model',
                        'created': created_at,
                        'owned_by': 'monolith',
                        'context_length': context_length,
                        'chat': chat_capable,
                        'model_kind': model_kind,
                        'capabilities': capabilities,
                        'endpoints': endpoints,
                        'thinking': thinking_capability,
                    }],
                })
                return
            self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def do_POST(self):
            if not self._check_auth():
                return
            path = self.path.split('?', 1)[0]
            if path in ('/v1/chat/completions', '/chat/completions'):
                if not chat_capable:
                    self._send_error(400, 'This model is a completion-only base model and does not support /v1/chat/completions. Use POST /v1/completions with a text prompt instead.')
                    return
                self._handle_chat()
            elif path in ('/v1/completions', '/completions'):
                self._handle_completion()
            else:
                self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def _sampling_args(self, req: dict, prompt_ids: list[int], extra_stops: list[str]):
            max_tok = req.get('max_completion_tokens')
            if max_tok is None:
                max_tok = req.get('max_tokens', req.get('max_output_tokens'))
            avail = context_length - len(prompt_ids)
            if avail < 1:
                raise ValueError(f'Prompt length ({len(prompt_ids)}) exceeds context ({context_length}).')
            if max_tok is None:
                # Unlimited by default: generate until EOS, bounded only by the
                # remaining context (and any model-level output ceiling).
                count = avail if default_max is None else min(default_max, avail)
            else:
                count = max(1, min(int(max_tok), avail))
            temp = float(req.get('temperature', default_temp))
            rep = float(req.get('repetition_penalty', default_rep))
            rep_win = int(req.get('repetition_window', 64))
            min_p = float(req.get('min_p', default_min_p))
            seed = req.get('seed', None)
            if seed is not None:
                seed = int(seed)
            stops = list(dict.fromkeys(extra_stops + _parse_stop(req.get('stop'))))
            return count, dict(
                rep_penalty=rep, rep_window=rep_win, temperature=temp,
                min_p=min_p, seed=seed, stop_strings=stops,
            )

        def _start_sse(self):
            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()

        def _send_sse(self, data):
            line = f'data: {json.dumps(data, ensure_ascii=False)}\n\n' if not isinstance(data, str) else f'data: {data}\n\n'
            self.wfile.write(line.encode('utf-8'))
            self.wfile.flush()

        def _handle_chat(self):
            req = self._read_json()
            if req is None:
                return
            try:
                resolved = resolve_thinking(req, thinking_capability, default_thinking, default_preserve_thinking)
                prompt_text, family_stops = format_chat(ai.family, req.get('messages'), thinking=resolved, capability=thinking_capability)
                prompt_ids = ai.encode(prompt_text)
                count, kw = self._sampling_args(req, prompt_ids, family_stops)
            except Exception as e:
                self._send_error(400, str(e))
                return
            thinking_payload = {
                'mode': resolved['mode'], 'enabled': resolved['enabled'],
                'effort': resolved['effort'], 'preserve': resolved['preserve'],
            }

            stream = bool(req.get('stream', False))
            req_id = f'chatcmpl-{uuid.uuid4().hex[:24]}'
            ts = int(time.time())
            req_model = str(req.get('model') or model_id)

            if stream:
                self._start_sse()
                self._send_sse({
                    'id': req_id, 'object': 'chat.completion.chunk', 'created': ts, 'model': req_model,
                    'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}],
                })
                flt = ThinkStreamFilter(ai.family == 'qwen3_5', start_in_think=bool(ai.family == 'qwen3_5' and resolved['enabled']))
                try:
                    with lock:
                        for kind, payload in ai.stream_generate(prompt_ids, count, stop=True, **kw):
                            if kind == 'delta' and payload:
                                for field, piece in flt.feed(payload):
                                    self._send_sse({
                                        'id': req_id, 'object': 'chat.completion.chunk', 'created': ts, 'model': req_model,
                                        'choices': [{'index': 0, 'delta': {field: piece}, 'finish_reason': None}],
                                    })
                            elif kind == 'done':
                                for field, piece in flt.flush():
                                    self._send_sse({
                                        'id': req_id, 'object': 'chat.completion.chunk', 'created': ts, 'model': req_model,
                                        'choices': [{'index': 0, 'delta': {field: piece}, 'finish_reason': None}],
                                    })
                                self._send_sse({
                                    'id': req_id, 'object': 'chat.completion.chunk', 'created': ts, 'model': req_model,
                                    'choices': [{'index': 0, 'delta': {}, 'finish_reason': payload['finish_reason']}],
                                    'usage': {
                                        'prompt_tokens': payload['prompt'],
                                        'completion_tokens': payload['count'],
                                        'total_tokens': payload['prompt'] + payload['count'],
                                    },
                                    'timings': {
                                        'first_token_ms': round(payload['first_ms'], 2),
                                        'prompt_tps': round(payload['prompt_tps'], 2),
                                        'decode_tps': round(payload['decode_tps'], 2),
                                    },
                                    'thinking': thinking_payload,
                                })
                    self._send_sse('[DONE]')
                except BrokenPipeError:
                    pass
                return

            try:
                with lock:
                    result = None
                    for kind, payload in ai.stream_generate(prompt_ids, count, stop=True, emit=False, **kw):
                        if kind == 'done':
                            result = payload
                reasoning, content = split_thinking(result['text'], start_in_think=bool(resolved['enabled'])) if ai.family == 'qwen3_5' else (None, result['text'])
                message = {'role': 'assistant', 'content': content}
                if reasoning is not None:
                    message['reasoning_content'] = reasoning
                self._send_json(200, {
                    'id': req_id,
                    'object': 'chat.completion',
                    'created': ts,
                    'model': req_model,
                    'choices': [{
                        'index': 0,
                        'message': message,
                        'finish_reason': result['finish_reason'],
                    }],
                    'usage': {
                        'prompt_tokens': result['prompt'],
                        'completion_tokens': result['count'],
                        'total_tokens': result['prompt'] + result['count'],
                    },
                    'timings': {
                        'first_token_ms': round(result['first_ms'], 2),
                        'prompt_tps': round(result['prompt_tps'], 2),
                        'decode_tps': round(result['decode_tps'], 2),
                    },
                    'thinking': thinking_payload,
                })
            except Exception as e:
                self._send_error(500, str(e), 'server_error')

        def _handle_completion(self):
            req = self._read_json()
            if req is None:
                return
            try:
                prompt_text = _extract_text(req.get('prompt', ''))
                if not prompt_text:
                    raise ValueError('prompt must be a non-empty string')
                prompt_ids = ai.encode(prompt_text)
                count, kw = self._sampling_args(req, prompt_ids, [])
            except Exception as e:
                self._send_error(400, str(e))
                return

            stream = bool(req.get('stream', False))
            req_id = f'cmpl-{uuid.uuid4().hex[:24]}'
            ts = int(time.time())
            req_model = str(req.get('model') or model_id)

            if stream:
                self._start_sse()
                try:
                    with lock:
                        for kind, payload in ai.stream_generate(prompt_ids, count, stop=True, **kw):
                            if kind == 'delta' and payload:
                                self._send_sse({
                                    'id': req_id, 'object': 'text_completion', 'created': ts, 'model': req_model,
                                    'choices': [{'index': 0, 'text': payload, 'finish_reason': None}],
                                })
                            elif kind == 'done':
                                self._send_sse({
                                    'id': req_id, 'object': 'text_completion', 'created': ts, 'model': req_model,
                                    'choices': [{'index': 0, 'text': '', 'finish_reason': payload['finish_reason']}],
                                    'usage': {
                                        'prompt_tokens': payload['prompt'],
                                        'completion_tokens': payload['count'],
                                        'total_tokens': payload['prompt'] + payload['count'],
                                    },
                                    'timings': {
                                        'first_token_ms': round(payload['first_ms'], 2),
                                        'prompt_tps': round(payload['prompt_tps'], 2),
                                        'decode_tps': round(payload['decode_tps'], 2),
                                    },
                                })
                    self._send_sse('[DONE]')
                except BrokenPipeError:
                    pass
                return

            try:
                with lock:
                    result = None
                    for kind, payload in ai.stream_generate(prompt_ids, count, stop=True, emit=False, **kw):
                        if kind == 'done':
                            result = payload
                self._send_json(200, {
                    'id': req_id,
                    'object': 'text_completion',
                    'created': ts,
                    'model': req_model,
                    'choices': [{
                        'index': 0,
                        'text': result['text'],
                        'finish_reason': result['finish_reason'],
                    }],
                    'usage': {
                        'prompt_tokens': result['prompt'],
                        'completion_tokens': result['count'],
                        'total_tokens': result['prompt'] + result['count'],
                    },
                    'timings': {
                        'first_token_ms': round(result['first_ms'], 2),
                        'prompt_tps': round(result['prompt_tps'], 2),
                        'decode_tps': round(result['decode_tps'], 2),
                    },
                })
            except Exception as e:
                self._send_error(500, str(e), 'server_error')

    httpd = ThreadingHTTPServer((host, port), Handler)
    base = f'http://{host}:{port}'
    print(f'Aria API server listening on {base}', file=sys.stderr)
    print(f'  Model:   {model_id} ({ai.family}, {ai.mode}) on {ai.device}', file=sys.stderr)
    if chat_capable:
        if thinking_capability.get('supported'):
            modes = '/'.join(thinking_capability.get('modes', []))
            print(f'  API:     chat-capable | Thinking: {modes} (default {thinking_capability.get("default")})', file=sys.stderr)
        else:
            print('  API:     chat-capable | Thinking: not supported', file=sys.stderr)
    else:
        print('  API:     completion-only (base model; chat completions disabled)', file=sys.stderr)
    print(f'  Context: {context_length} tokens | Max output: {default_max if default_max is not None else "unlimited (until EOS)"}', file=sys.stderr)
    route_text = ' | '.join([f'GET {base}/v1/models'] + [f'POST {base}{p}' for p in endpoints] + [f'GET {base}/health'])
    print(f'  Routes:  {route_text}', file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
