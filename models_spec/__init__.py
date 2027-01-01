"""Model family registry and auto-detection for Aria."""
from pathlib import Path
import json, os

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'bin' / ('aria.exe' if os.name == 'nt' else 'aria')
DEFAULT = ROOT / 'models/gemma-3-270m'

ALIASES = {
    'gemma': ROOT / 'models/gemma-3-270m',
    'gemma3': ROOT / 'models/gemma-3-270m',
    'gemma-3-270m': ROOT / 'models/gemma-3-270m',
    'qwen': ROOT / 'models/qwen3.5-2b',
    'qwen3.5': ROOT / 'models/qwen3.5-2b',
    'qwen3.5-2b': ROOT / 'models/qwen3.5-2b',
    'qwen3_5': ROOT / 'models/qwen3.5-2b',
    'pascal': ROOT / 'models/pascal-mini-base',
    'pascal-mini': ROOT / 'models/pascal-mini-base',
    'pascal-mini-base': ROOT / 'models/pascal-mini-base',
    'aspas': ROOT / 'models/pascal-mini-base',
}

def resolve_model(spec):
    if spec is None:
        return DEFAULT
    key = str(spec).strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    p = Path(spec)
    if p.exists():
        return p.resolve()
    cand = ROOT / 'models' / spec
    if cand.exists():
        return cand.resolve()
    parent_cand = ROOT.parent / 'models' / spec
    if parent_cand.exists():
        return parent_cand.resolve()
    return p.resolve()

def detect_family(folder: Path) -> str:
    cfg_path = folder / 'config.json'
    if not cfg_path.is_file():
        name = folder.name.lower()
        if 'qwen3.5' in name or 'qwen3_5' in name:
            return 'qwen3_5'
        if 'pascal' in name:
            return 'pascal'
        return 'gemma3'
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    if cfg.get('architecture') == 'aspas_rlm_v11':
        return 'pascal'
    mt = str(cfg.get('model_type', '')).lower()
    if mt in ('qwen3_5', 'qwen3_5_text','qwen3_5_moe','qwen3_5_moe_text'):
        return 'qwen3_5'
    if mt in ('gemma3', 'gemma3_text'):
        return 'gemma3'
    raise ValueError(f'Unsupported model_type in {cfg_path}: {mt}')

def get_spec(family: str):
    if family == 'gemma3':
        from . import gemma3
        return gemma3
    if family == 'qwen3_5':
        from . import qwen3_5
        return qwen3_5
    if family == 'pascal':
        from . import pascal
        return pascal
    raise ValueError(f'Unknown model family: {family}')
