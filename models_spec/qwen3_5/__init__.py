"""Qwen3.5 family metadata (banked v2 only)."""
from pathlib import Path
from .. import ROOT

FAMILY = 'qwen3_5'
ARCH_ID = 1
VOCAB = 248320
CAPACITY = 16384
BOS_ID = None
EOS_IDS = (248044, 248046)
DEFAULT = ROOT / 'models/qwen3.5-2b'

def default_params(mode: str):
    # [P0..P4 unused by v2, SPLITS unused, BATCH]
    if mode == 'bf16':
        return [64, 64, 64, 64, 64, 4, 8]
    return [64, 64, 64, 64, 32, 4, 16]
