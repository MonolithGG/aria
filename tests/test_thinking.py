"""CPU-only tests for capability-aware thinking support (no GPU required)."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thinking import (  # noqa: E402
    default_capability, detect_template_thinking, encode_flags, decode_flags,
    encode_capability_json, decode_capability_json, resolve_thinking, no_thinking,
)
from server import format_chat, split_thinking, ThinkStreamFilter  # noqa: E402

FIXTURES = ROOT / 'tests' / 'fixtures'


def load_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding='utf8')


def test_detection_local_and_families():
    q35_path = ROOT / 'models' / 'qwen3.5-2b' / 'tokenizer_config.json'
    if q35_path.is_file():
        template = json.loads(q35_path.read_text(encoding='utf8')).get('chat_template', '')
        cap = detect_template_thinking(template)
        assert cap['supported'] is True and cap['modes'] == ['off', 'low', 'medium', 'high'], cap
        assert cap['default'] == 'off' and cap['efforts'] == ['low', 'medium', 'high']
        assert cap['preserve'] is False and cap['preserve_default'] is False
    assert detect_template_thinking('<start_of_turn>user')['supported'] is False
    assert default_capability('qwen3_5', True)['modes'] == ['off', 'low', 'medium', 'high']
    assert default_capability('qwen3_5', False)['supported'] is False
    assert default_capability('gemma3', True)['supported'] is False


def test_detection_native_templates():
    cap38 = detect_template_thinking(load_fixture('qwen3.8_chat_template.jinja'))
    assert cap38['supported'] is True
    assert cap38['modes'] == ['off', 'low', 'medium', 'xhigh'], cap38
    assert cap38['default'] == 'xhigh' and cap38['efforts'] == ['low', 'medium', 'xhigh']
    assert cap38['preserve'] is True and cap38['preserve_default'] is True
    assert 'Reasoning effort is set to low.' in cap38['instructions'].get('low', '')
    assert 'Reasoning effort is set to xhigh.' in cap38['instructions'].get('xhigh', '')
    assert 'medium' not in cap38['instructions']

    moe = detect_template_thinking(load_fixture('qwen3.8_moe_chat_template.jinja'))
    assert moe['modes'] == ['low', 'medium', 'xhigh'], moe
    assert moe['default'] == 'xhigh' and moe['preserve'] is True

    cap36 = detect_template_thinking(load_fixture('qwen3.6_chat_template.jinja'))
    assert cap36['modes'] == ['off', 'low', 'medium', 'high'], cap36
    assert cap36['default'] == 'medium' and cap36['efforts'] == ['low', 'medium', 'high']
    assert cap36['preserve'] is True and cap36['preserve_default'] is False


def test_pack_detection_files():
    import shutil
    import tempfile
    from pack import detect_thinking
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(FIXTURES / 'qwen3.8_chat_template.jinja', folder / 'chat_template.jinja')
        cap = detect_thinking(folder, None, 'qwen3_5', True)
        assert cap['modes'] == ['off', 'low', 'medium', 'xhigh'] and cap['default'] == 'xhigh'
        assert cap['preserve'] is True and cap['preserve_default'] is True
        assert 'low' in cap['instructions']
        shutil.copyfile(FIXTURES / 'qwen3.6_chat_template.jinja', folder / 'chat_template.jinja')
        (folder / 'tokenizer_config.json').write_text(json.dumps({'chat_template': load_fixture('qwen3.8_moe_chat_template.jinja')}), encoding='utf8')
        cap2 = detect_thinking(folder, None, 'qwen3_5', True)
        assert cap2['modes'] == ['low', 'medium', 'xhigh'], cap2


def test_flags_and_json_roundtrip():
    caps = [no_thinking(), default_capability('qwen3_5', True), detect_template_thinking(load_fixture('qwen3.8_chat_template.jinja'))]
    for cap in caps:
        flags = encode_flags(cap)
        decoded = decode_flags(flags, 'qwen3_5', True)
        if cap['supported']:
            assert decoded['modes'] == cap['modes'] and decoded['default'] == cap['default'], (cap, decoded)
            assert decoded['preserve'] == cap['preserve'] and decoded['efforts'] == cap['efforts']
        else:
            # legacy qwen3_5 fallback applies when flags are zero
            assert decoded['supported'] is True and decoded['modes'] == ['off', 'low', 'medium', 'high']
    assert decode_flags(0, 'qwen3_5', True)['modes'] == ['off', 'low', 'medium', 'high']
    assert decode_flags(0, 'gemma3', True)['supported'] is False
    assert decode_flags(0, 'pascal', False)['supported'] is False

    cap38 = detect_template_thinking(load_fixture('qwen3.8_chat_template.jinja'))
    raw = encode_capability_json(cap38)
    restored = decode_capability_json(raw)
    assert restored == cap38, (restored, cap38)
    moe = detect_template_thinking(load_fixture('qwen3.8_moe_chat_template.jinja'))
    restored_moe = decode_capability_json(encode_capability_json(moe))
    assert restored_moe['modes'] == ['low', 'medium', 'xhigh'] and 'off' not in restored_moe['modes']


def test_resolve_toggle_and_effort():
    cap35 = default_capability('qwen3_5', True)
    assert resolve_thinking({}, cap35)['mode'] == 'off'
    assert resolve_thinking({'enable_thinking': True}, cap35)['mode'] == 'medium'
    assert resolve_thinking({'reasoning_effort': 'low'}, cap35)['mode'] == 'low'
    assert resolve_thinking({'reasoning_effort': 'high'}, cap35)['mode'] == 'high'
    assert resolve_thinking({'reasoning_effort': 'xhigh'}, cap35)['mode'] == 'high'
    assert resolve_thinking({'reasoning_effort': 'none'}, cap35)['mode'] == 'off'
    assert resolve_thinking({'chat_template_kwargs': {'enable_thinking': False}}, cap35)['enabled'] is False

    cap38 = detect_template_thinking(load_fixture('qwen3.8_chat_template.jinja'))
    assert resolve_thinking({}, cap38)['mode'] == 'xhigh'
    assert resolve_thinking({'reasoning_effort': 'low'}, cap38)['mode'] == 'low'
    assert resolve_thinking({'reasoning_effort': 'medium'}, cap38)['mode'] == 'medium'
    assert resolve_thinking({'reasoning_effort': 'high'}, cap38)['mode'] == 'xhigh'
    assert resolve_thinking({'reasoning_effort': 'none'}, cap38)['mode'] == 'off'
    assert resolve_thinking({'enable_thinking': False}, cap38)['mode'] == 'off'
    assert resolve_thinking({'enable_thinking': True}, cap38)['mode'] == 'xhigh'
    assert resolve_thinking({'preserve_thinking': False}, cap38)['preserve'] is False
    assert resolve_thinking({}, cap38)['preserve'] is True

    moe = detect_template_thinking(load_fixture('qwen3.8_moe_chat_template.jinja'))
    try:
        resolve_thinking({'enable_thinking': False}, moe)
        raise AssertionError('expected off rejection')
    except ValueError as exc:
        assert 'cannot be disabled' in str(exc).lower() or 'unsupported' in str(exc).lower()

    try:
        resolve_thinking({'enable_thinking': True}, no_thinking())
        raise AssertionError('expected unsupported error')
    except ValueError as exc:
        assert 'does not support' in str(exc)
    assert resolve_thinking({'enable_thinking': False}, no_thinking())['mode'] == 'off'


def test_qwen35_prompt():
    cap = default_capability('qwen3_5', True)
    off = resolve_thinking({'enable_thinking': False}, cap)
    prompt, stops = format_chat('qwen3_5', [
        {'role': 'system', 'content': 'Be brief.'},
        {'role': 'user', 'content': 'Hi'},
        {'role': 'assistant', 'content': 'Hello', 'reasoning_content': 'hidden'},
        {'role': 'user', 'content': 'Again'},
    ], thinking=off, capability=cap)
    assert stops == ['<|im_end|>', '<|endoftext|>']
    assert '<|im_start|>system\nBe brief.<|im_end|>\n' in prompt
    assert '<|im_start|>assistant\nHello<|im_end|>\n' in prompt
    assert 'hidden' not in prompt
    assert prompt.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')

    medium = resolve_thinking({'enable_thinking': True}, cap)
    prompt_medium, _ = format_chat('qwen3_5', [{'role': 'user', 'content': 'Hi'}], thinking=medium, capability=cap)
    assert prompt_medium.endswith('<|im_start|>assistant\n<think>\n')
    assert 'Reasoning effort' not in prompt_medium

    low = resolve_thinking({'reasoning_effort': 'low'}, cap)
    prompt_low, _ = format_chat('qwen3_5', [{'role': 'user', 'content': 'Hi'}], thinking=low, capability=cap)
    assert '<|im_start|>system\nReasoning effort is set to low.' in prompt_low
    assert prompt_low.endswith('<|im_start|>assistant\n<think>\n')

    high = resolve_thinking({'reasoning_effort': 'high'}, cap)
    prompt_high, _ = format_chat('qwen3_5', [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'}], thinking=high, capability=cap)
    assert '<|im_start|>system\nReasoning effort is set to high.' in prompt_high
    assert 'Be brief.' in prompt_high
    assert prompt_high.endswith('<|im_start|>assistant\n<think>\n')


def test_qwen38_prompt_and_preserve():
    cap = detect_template_thinking(load_fixture('qwen3.8_chat_template.jinja'))
    history = [
        {'role': 'user', 'content': 'Question 1'},
        {'role': 'assistant', 'content': 'Answer 1', 'reasoning_content': 'Thought 1'},
        {'role': 'user', 'content': 'Question 2'},
    ]
    low = resolve_thinking({'reasoning_effort': 'low'}, cap)
    prompt, _ = format_chat('qwen3_5', history, thinking=low, capability=cap)
    assert '<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused' in prompt
    assert '<think>\nThought 1\n</think>\n\nAnswer 1' in prompt
    assert prompt.endswith('<|im_start|>assistant\n<think>\n')

    stripped = resolve_thinking({'reasoning_effort': 'medium', 'preserve_thinking': False}, cap)
    prompt2, _ = format_chat('qwen3_5', history, thinking=stripped, capability=cap)
    assert 'Thought 1' not in prompt2
    assert '<|im_start|>assistant\nAnswer 1<|im_end|>\n' in prompt2
    assert 'Reasoning effort is set' not in prompt2
    assert prompt2.endswith('<|im_start|>assistant\n<think>\n')

    off = resolve_thinking({'reasoning_effort': 'off'}, cap)
    prompt3, _ = format_chat('qwen3_5', [{'role': 'system', 'content': 'Sys'}, {'role': 'user', 'content': 'Q'}], thinking=off, capability=cap)
    assert '<|im_start|>system\nSys<|im_end|>\n' in prompt3
    assert prompt3.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')


def test_qwen36_preserve_default_and_off():
    cap = detect_template_thinking(load_fixture('qwen3.6_chat_template.jinja'))
    assert resolve_thinking({}, cap)['mode'] == 'medium'
    assert resolve_thinking({}, cap)['preserve'] is False
    assert resolve_thinking({'preserve_thinking': True}, cap)['preserve'] is True
    assert resolve_thinking({'enable_thinking': False}, cap)['mode'] == 'off'


def test_stream_filter():
    flt = ThinkStreamFilter(True)
    out = []
    for chunk in ['<thi', 'nk>\nplan', 'ning\n</think>\n\nHello', ' world']:
        out.extend(flt.feed(chunk))
    out.extend(flt.flush())
    reasoning = ''.join(piece for field, piece in out if field == 'reasoning_content')
    content = ''.join(piece for field, piece in out if field == 'content')
    assert reasoning.strip() == 'planning', (reasoning, out)
    assert content.startswith('Hello'), (content, out)
    assert split_thinking('<think>\nwhy\n</think>\n\nanswer') == ('why', 'answer')
    assert split_thinking('planning\n</think>\n\nanswer', start_in_think=True) == ('planning', 'answer')
    assert split_thinking('still thinking', start_in_think=True) == ('still thinking', '')
    flt2 = ThinkStreamFilter(True, start_in_think=True)
    out2 = []
    for chunk in ['rea', 'soning\n</think>\n\nHi', ' there']:
        out2.extend(flt2.feed(chunk))
    out2.extend(flt2.flush())
    assert ''.join(piece for field, piece in out2 if field == 'reasoning_content').strip() == 'reasoning', out2
    assert ''.join(piece for field, piece in out2 if field == 'content') == 'Hi there', out2


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('PASS', name)
    print('ALL PASS')
