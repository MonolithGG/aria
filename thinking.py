"""Capability-aware thinking/reasoning mode detection and resolution.

Models advertise their thinking controls through the chat template
(tokenizer_config.json -> chat_template, or a sibling chat_template.jinja):
  * enable_thinking: boolean toggle (false may be rejected by some templates)
  * reasoning_effort: native effort levels (e.g. low/medium/xhigh), default via
    the template's |default('...') expression
  * preserve_thinking: whether historical reasoning_content is kept in prompts

Aria detects those variables statically and, when Jinja2 is available at pack
time, probes the template with candidate levels to record the exact levels,
default, off support, preserve default and reasoning instructions. Packs store
the resulting descriptor in the header; legacy packs fall back to the family
default (Qwen3.5 gets Aria's standard off/low/medium/high effort levels).
"""
from __future__ import annotations
import json
import re

MODE_ORDER = ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'on']
EFFORT_ORDER = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']
MODE_BITS = {
    'off': 1 << 1,
    'on': 1 << 2,
    'low': 1 << 3,
    'medium': 1 << 4,
    'high': 1 << 5,
    'xhigh': 1 << 6,
    'minimal': 1 << 7,
    'max': 1 << 8,
}
SUPPORTED_BIT = 1 << 0
PRESERVE_BIT = 1 << 9
PRESERVE_DEFAULT_BIT = 1 << 10
DEFAULT_SHIFT = 16
DEFAULT_CODES = {'off': 0, 'on': 1, 'minimal': 2, 'low': 3, 'medium': 4, 'high': 5, 'xhigh': 6, 'max': 7}
CAPABILITY_JSON_OFFSET = 128
CAPABILITY_JSON_LIMIT = 2048 - CAPABILITY_JSON_OFFSET

OFF_VALUES = {'off', 'none', 'disabled', 'disable', 'false', '0', 'no'}
ON_VALUES = {'on', 'enabled', 'enable', 'true', '1', 'yes'}
AUTO_VALUES = {'', 'auto', 'default'}

DEFAULT_INSTRUCTIONS = {
    'minimal': 'Reasoning effort is set to minimal. Keep your thinking to an absolute minimum and answer directly.',
    'low': 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.',
    'high': 'Reasoning effort is set to high. Think through the task carefully, validate key assumptions, and prioritize correctness and clarity in the final answer.',
    'xhigh': 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.',
    'max': 'Reasoning effort is set to max. Think as thoroughly as possible, explore alternatives, and verify every step before answering.',
}


def no_thinking() -> dict:
    return {'supported': False, 'modes': [], 'default': None, 'efforts': [], 'preserve': False,
            'preserve_default': False, 'instructions': {}}


def default_capability(family: str | None = None, chat: bool = True) -> dict:
    """Capability inferred for legacy packs that carry no thinking metadata."""
    if not chat:
        return no_thinking()
    if family == 'qwen3_5':
        # Qwen3.5 official templates expose enable_thinking (off by default) and
        # omit historical reasoning content. Aria adds low/medium/high effort
        # levels via reasoning instructions when the template has no native
        # reasoning_effort variable.
        return {
            'supported': True,
            'modes': ['off', 'low', 'medium', 'high'],
            'default': 'off',
            'efforts': ['low', 'medium', 'high'],
            'preserve': False,
            'preserve_default': False,
            'instructions': {},
        }
    return no_thinking()


def _sort_levels(levels: list[str]) -> list[str]:
    known = [level for level in EFFORT_ORDER if level in levels]
    unknown = []
    for level in levels:
        if level not in EFFORT_ORDER and level not in unknown:
            unknown.append(level)
    return known + unknown


def _extract_levels(text: str) -> list[str]:
    found: list[str] = []
    def add(value: str):
        value = value.lower()
        if value in ('none', 'off', 'disabled', 'disable', 'true', 'false'):
            return
        if value not in found:
            found.append(value)
    var = r'(?:reasoning_effort|resolved_reasoning_effort|reasoning_strength)'
    for match in re.finditer(var + r'[^%{}]{0,80}?(?:not\s+in|\bin)\s*[\(\[]([^\)\]]+)[\)\]]', text, re.S):
        for quoted in re.findall(r"['\"]([A-Za-z0-9_-]+)['\"]", match.group(1)):
            add(quoted)
    for match in re.finditer(var + r"\s*(?:==|!=)\s*['\"]([A-Za-z0-9_-]+)['\"]", text):
        add(match.group(1))
    if not found:
        # Fallback: quoted level names near any reasoning_effort mention.
        for match in re.finditer(var, text):
            window = text[max(0, match.start() - 180):match.start() + 520]
            for quoted in re.findall(r"['\"]([A-Za-z0-9_-]+)['\"]", window):
                if quoted.lower() in EFFORT_ORDER:
                    add(quoted)
    return _sort_levels(found)


def _static_detect(template: str) -> dict:
    text = str(template)
    has_enable = 'enable_thinking' in text
    has_effort = 'reasoning_effort' in text or 'reasoning_strength' in text
    has_preserve = 'preserve_thinking' in text
    if not (has_enable or has_effort):
        return no_thinking()

    off_allowed = True
    if has_enable:
        raise_match = re.search(
            r'enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false\s*%\}\s*\{\{-?\s*raise_exception\(([^)]*)\)',
            text, re.S)
        if raise_match and any(word in raise_match.group(1).lower() for word in ('not supported', 'cannot', 'disabl', 'unsupported')):
            off_allowed = False

    levels = _extract_levels(text) if has_effort else []
    if has_effort and not levels:
        levels = ['low', 'medium', 'high']

    if has_enable:
        if re.search(r'enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+true', text):
            default_enabled = False
        elif re.search(r'enable_thinking\s+is\s+undefined\s+or\s+enable_thinking\s+is\s+true', text):
            default_enabled = True
        elif re.search(r'enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false', text):
            default_enabled = True
        else:
            default_enabled = True
    else:
        default_enabled = True

    if has_effort:
        default_effort = None
        match = re.search(r"reasoning_effort\s*\|\s*default\(\s*['\"]([A-Za-z0-9_-]+)['\"]\s*\)", text)
        if match and match.group(1).lower() in levels:
            default_effort = match.group(1).lower()
        elif 'medium' in levels:
            default_effort = 'medium'
        else:
            default_effort = levels[len(levels) // 2]
        modes = (['off'] if (has_enable and off_allowed) else []) + levels
        default = default_effort if default_enabled else ('off' if 'off' in modes else default_effort)
        efforts = levels
    else:
        modes = (['off'] if off_allowed else []) + ['low', 'medium', 'high']
        efforts = ['low', 'medium', 'high']
        default = 'medium' if default_enabled else ('off' if 'off' in modes else 'medium')

    preserve_default = False
    if has_preserve:
        if re.search(r'preserve_thinking\s+is\s+undefined\s+or\s+preserve_thinking\s+is\s+true', text):
            preserve_default = True
        else:
            preserve_default = False

    return {
        'supported': True,
        'modes': modes,
        'default': default,
        'efforts': efforts,
        'preserve': bool(has_preserve),
        'preserve_default': bool(preserve_default),
        'instructions': {},
    }


def _probe_template(template: str, static: dict) -> dict | None:
    """Render the chat template with candidate settings (needs jinja2)."""
    try:
        import jinja2
    except Exception:
        return None
    text = str(template)
    has_enable = 'enable_thinking' in text
    has_effort = 'reasoning_effort' in text or 'reasoning_strength' in text
    has_preserve = 'preserve_thinking' in text
    if not (has_enable or has_effort):
        return None
    try:
        clean = re.sub(r'\{%-?\s*(?:end)?generation\s*-?%\}', '', text)
        try:
            env = jinja2.Environment(extensions=['jinja2.ext.loopcontrols'])
        except Exception:
            env = jinja2.Environment()
        def raise_exception(message=''):
            raise ValueError(str(message))
        env.globals['raise_exception'] = raise_exception
        tmpl = env.from_string(clean)
    except Exception:
        return None

    def render(messages, **extra):
        ctx = {
            'messages': messages,
            'tools': [],
            'bos_token': '',
            'eos_token': '',
            'add_generation_prompt': True,
        }
        ctx.update(extra)
        return tmpl.render(**ctx)

    simple = [{'role': 'user', 'content': 'Hi'}]
    result: dict = {}

    def try_render(**extra):
        try:
            return render(simple, **extra), None
        except Exception as exc:
            return None, str(exc)

    try:
        default_out, default_err = try_render()
    except Exception:
        default_out, default_err = None, 'error'

    if has_enable:
        on_out, on_err = try_render(enable_thinking=True)
        off_out, off_err = try_render(enable_thinking=False)
        if on_out is not None:
            if default_out is not None:
                result_default_enabled = (default_out == on_out)
            else:
                result_default_enabled = True
            if off_out is not None and off_out != on_out:
                off_allowed = True
            elif off_err is not None:
                off_allowed = False
            else:
                off_allowed = False
            result['_default_enabled'] = result_default_enabled
            result['_off_allowed'] = off_allowed
    else:
        result['_default_enabled'] = True
        result['_off_allowed'] = False

    default_enabled = result.get('_default_enabled', True)
    off_allowed = result.get('_off_allowed', True)

    if has_effort:
        candidates = _sort_levels(list(dict.fromkeys(EFFORT_ORDER + _extract_levels(text))))
        outputs: dict[str, str] = {}
        for candidate in candidates:
            out, err = try_render(enable_thinking=True if has_enable else True, reasoning_effort=candidate, reasoning_strength=candidate)
            if out is None and has_enable:
                out, err = try_render(reasoning_effort=candidate, reasoning_strength=candidate)
            if out is not None:
                outputs[candidate] = out
        levels = [candidate for candidate in candidates if candidate in outputs]
        distinct = len(set(outputs.values()))
        if levels and distinct > 1:
            ordered = _sort_levels(levels)
            default_effort = None
            if default_out is not None:
                for level in ordered:
                    if outputs[level] == default_out:
                        default_effort = level
                        break
            if default_effort is None:
                default_effort = 'medium' if 'medium' in ordered else ordered[len(ordered) // 2]
            modes = (['off'] if (has_enable and off_allowed) else []) + ordered
            default = default_effort if default_enabled else ('off' if 'off' in modes else default_effort)
            instructions = {}
            for level in ordered:
                match = re.match(r'^<\|im_start\|>system\n(.*?)<\|im_end\|>\n', outputs[level], re.S)
                if match:
                    body = match.group(1).strip()
                    if body:
                        instructions[level] = body
            result.update({
                'supported': True,
                'modes': modes,
                'default': default,
                'efforts': ordered,
                'instructions': instructions,
            })
        else:
            result.update(_static_effort_part(static, has_enable, off_allowed, default_enabled))
    else:
        result.update(_static_effort_part(static, has_enable, off_allowed, default_enabled))

    if has_preserve:
        history = [
            {'role': 'user', 'content': 'Q1'},
            {'role': 'assistant', 'content': 'ANS', 'reasoning_content': 'THOUGHT'},
            {'role': 'user', 'content': 'Q2'},
        ]
        try:
            undef = render(history)
            with_true = render(history, preserve_thinking=True)
            with_false = render(history, preserve_thinking=False)
            if 'THOUGHT' in with_true and 'THOUGHT' not in with_false:
                result['preserve'] = True
                result['preserve_default'] = ('THOUGHT' in undef)
            else:
                result['preserve'] = False
                result['preserve_default'] = False
        except Exception:
            pass

    result.pop('_default_enabled', None)
    result.pop('_off_allowed', None)
    return result or None


def _static_effort_part(static: dict, has_enable: bool, off_allowed: bool, default_enabled: bool) -> dict:
    if has_enable:
        modes = (['off'] if off_allowed else []) + ['low', 'medium', 'high']
        efforts = ['low', 'medium', 'high']
        default = 'medium' if default_enabled else ('off' if 'off' in modes else 'medium')
        return {'supported': True, 'modes': modes, 'default': default, 'efforts': efforts, 'instructions': {}}
    return {
        'supported': static.get('supported', False),
        'modes': static.get('modes', []),
        'default': static.get('default'),
        'efforts': static.get('efforts', []),
        'instructions': static.get('instructions', {}),
    }


def detect_template_thinking(template: str | None) -> dict:
    """Inspect a Jinja chat template and derive its thinking capability."""
    if not template:
        return no_thinking()
    static = _static_detect(template)
    if not static.get('supported'):
        return static
    probed = _probe_template(template, static)
    if probed:
        static.update(probed)
        # Ensure consistency
        modes = static.get('modes') or []
        if static.get('default') not in modes:
            static['default'] = 'off' if 'off' in modes else (modes[0] if modes else None)
        static['efforts'] = [mode for mode in modes if mode not in ('off', 'on')]
        static.setdefault('preserve', False)
        static.setdefault('preserve_default', False)
        static.setdefault('instructions', {})
    return static


def encode_flags(capability: dict | None) -> int:
    cap = capability or {}
    if not cap.get('supported'):
        return 0
    flags = SUPPORTED_BIT
    for mode in cap.get('modes', []):
        flags |= MODE_BITS.get(mode, 0)
    if cap.get('preserve'):
        flags |= PRESERVE_BIT
    if cap.get('preserve_default'):
        flags |= PRESERVE_DEFAULT_BIT
    flags |= (DEFAULT_CODES.get(cap.get('default'), 0) & 0xff) << DEFAULT_SHIFT
    return flags & 0xffffffff


def encode_capability_json(capability: dict | None) -> bytes:
    cap = capability or no_thinking()
    if not cap.get('supported'):
        return b''
    payload = {
        'v': 1,
        'supported': True,
        'modes': list(cap.get('modes') or []),
        'default': cap.get('default'),
        'efforts': list(cap.get('efforts') or []),
        'preserve': bool(cap.get('preserve')),
        'preserve_default': bool(cap.get('preserve_default')),
    }
    instructions = cap.get('instructions') or {}
    if instructions:
        payload['instructions'] = {str(k): str(v) for k, v in instructions.items() if v}
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    if len(raw) > CAPABILITY_JSON_LIMIT:
        payload.pop('instructions', None)
        raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    return raw if len(raw) <= CAPABILITY_JSON_LIMIT else b''


def decode_capability_json(raw: bytes) -> dict | None:
    if not raw:
        return None
    try:
        data = json.loads(raw.decode('utf8'))
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get('supported'):
        return None
    modes = [str(mode) for mode in data.get('modes', []) if isinstance(mode, str)]
    if not modes:
        return None
    default = data.get('default')
    if default not in modes:
        default = 'off' if 'off' in modes else modes[0]
    efforts = [str(mode) for mode in data.get('efforts', []) if isinstance(mode, str) and mode in modes]
    if not efforts:
        efforts = [mode for mode in modes if mode not in ('off', 'on')]
    instructions = data.get('instructions')
    if not isinstance(instructions, dict):
        instructions = {}
    return {
        'supported': True,
        'modes': modes,
        'default': default,
        'efforts': efforts,
        'preserve': bool(data.get('preserve')),
        'preserve_default': bool(data.get('preserve_default')),
        'instructions': {str(k): str(v) for k, v in instructions.items()},
    }


def decode_flags(flags: int, family: str | None = None, chat: bool = True) -> dict:
    if not flags:
        return default_capability(family, chat)
    if not (flags & SUPPORTED_BIT):
        return no_thinking()
    modes = [mode for mode in MODE_ORDER if flags & MODE_BITS.get(mode, 0)]
    if not modes:
        return no_thinking()
    code = (flags >> DEFAULT_SHIFT) & 0xff
    default = next((mode for mode, value in DEFAULT_CODES.items() if value == code and mode in modes), None)
    if default is None:
        default = 'off' if 'off' in modes else modes[0]
    efforts = [mode for mode in modes if mode not in ('off', 'on')]
    return {
        'supported': True,
        'modes': modes,
        'default': default,
        'efforts': efforts,
        'preserve': bool(flags & PRESERVE_BIT),
        'preserve_default': bool(flags & PRESERVE_DEFAULT_BIT),
        'instructions': {},
    }


def _pick(req: dict, key: str, kwargs: dict):
    if key in req and req[key] is not None:
        return req[key]
    if key in kwargs and kwargs[key] is not None:
        return kwargs[key]
    return None


def _is_off(value) -> bool:
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return value == 0
    return str(value).strip().lower() in OFF_VALUES


def _nearest_effort(value: str, efforts: list[str]) -> str:
    aliases = {
        'med': 'medium', 'mid': 'medium',
        'extra-high': 'xhigh', 'extra_high': 'xhigh', 'x-high': 'xhigh',
        'very-high': 'xhigh', 'very_high': 'xhigh',
    }
    value = aliases.get(value, value)
    if value in efforts:
        return value
    if value in EFFORT_ORDER:
        target = EFFORT_ORDER.index(value)
        ranked = sorted(efforts, key=lambda item: (
            abs(EFFORT_ORDER.index(item) - target) if item in EFFORT_ORDER else 99,
            -EFFORT_ORDER.index(item) if item in EFFORT_ORDER else 0,
        ))
        return ranked[0]
    raise ValueError(f'Unsupported reasoning effort {value!r}. Supported: {", ".join(efforts)}.')


def _mode_from_value(value, cap: dict) -> str:
    modes = cap.get('modes') or []
    efforts = cap.get('efforts') or []
    text = str(value).strip().lower()
    if text in OFF_VALUES:
        return 'off'
    if text in ON_VALUES:
        if 'on' in modes:
            return 'on'
        if efforts:
            default = cap.get('default')
            if default in efforts:
                return default
            return 'medium' if 'medium' in efforts else efforts[len(efforts) // 2]
        return 'off'
    if text in AUTO_VALUES:
        default = cap.get('default')
        if default in modes:
            return default
        return 'off' if 'off' in modes else (modes[0] if modes else 'off')
    if text in modes:
        return text
    if efforts:
        return _nearest_effort(text, efforts)
    if 'on' in modes and text in EFFORT_ORDER:
        return 'on'
    raise ValueError(f'Unsupported thinking mode {value!r}. Supported: {", ".join(modes)}.')


def resolve_thinking(req: dict, capability: dict | None, default_mode=None, default_preserve=None) -> dict:
    """Resolve an API request into a concrete thinking configuration."""
    cap = capability or no_thinking()
    kwargs = req.get('chat_template_kwargs') if isinstance(req, dict) else None
    if not isinstance(kwargs, dict):
        kwargs = {}
    raw_effort = _pick(req, 'reasoning_effort', kwargs)
    raw_enable = _pick(req, 'enable_thinking', kwargs)
    raw_thinking = _pick(req, 'thinking', kwargs)
    raw_reasoning = _pick(req, 'reasoning', kwargs)
    raw_preserve = _pick(req, 'preserve_thinking', kwargs)

    explicit_off = any(_is_off(value) for value in (raw_effort, raw_enable, raw_thinking, raw_reasoning) if value is not None)

    requested = None
    if not explicit_off:
        if raw_effort is not None and str(raw_effort).strip().lower() not in AUTO_VALUES:
            requested = raw_effort
        elif raw_thinking is not None and not isinstance(raw_thinking, bool) and str(raw_thinking).strip().lower() not in AUTO_VALUES:
            requested = raw_thinking
        elif raw_reasoning is not None and not isinstance(raw_reasoning, bool) and str(raw_reasoning).strip().lower() not in AUTO_VALUES:
            requested = raw_reasoning
        elif raw_enable is not None:
            requested = True if (raw_enable is True or str(raw_enable).strip().lower() in ON_VALUES) else None
        elif raw_thinking is not None:
            requested = bool(raw_thinking)
        elif raw_reasoning is not None:
            requested = bool(raw_reasoning)

    if not cap.get('supported'):
        if explicit_off or requested is None:
            if default_mode not in (None, False):
                if not (isinstance(default_mode, str) and default_mode.strip().lower() in (AUTO_VALUES | OFF_VALUES)):
                    raise ValueError('This model does not support thinking/reasoning modes.')
            return {'supported': False, 'mode': 'off', 'enabled': False, 'effort': None, 'preserve': False}
        raise ValueError('This model does not support thinking/reasoning modes.')

    if explicit_off:
        mode = 'off'
    elif requested is None:
        if default_mode is None or (isinstance(default_mode, str) and default_mode.strip().lower() in AUTO_VALUES):
            mode = cap.get('default')
        else:
            mode = _mode_from_value(default_mode, cap)
    elif requested is True:
        mode = _mode_from_value('on', cap)
    else:
        mode = _mode_from_value(requested, cap)

    if mode is None:
        mode = 'off'

    modes = cap.get('modes') or []
    if mode == 'off' and 'off' not in modes:
        raise ValueError('Thinking cannot be disabled for this model.')
    if mode not in modes:
        raise ValueError(f'Unsupported thinking mode {mode!r}. Supported: {", ".join(modes)}.')

    preserve = False
    if cap.get('preserve'):
        if raw_preserve is None:
            preserve = bool(cap.get('preserve_default', False)) if default_preserve is None else bool(default_preserve)
        elif isinstance(raw_preserve, bool):
            preserve = raw_preserve
        else:
            preserve = str(raw_preserve).strip().lower() in ON_VALUES

    effort = mode if mode in (cap.get('efforts') or []) else None
    return {
        'supported': True,
        'mode': mode,
        'enabled': mode != 'off',
        'effort': effort,
        'preserve': preserve,
    }
