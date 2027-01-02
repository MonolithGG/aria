"""Gemma 3 family metadata (banked v2 only)."""
from pathlib import Path
from .. import ROOT

FAMILY = 'gemma3'
ARCH_ID = 0
VOCAB = 262144
CAPACITY = 32768
BOS_ID = 2
EOS_IDS = (1,)
DEFAULT = ROOT / 'models/gemma-3-270m'

def default_params(mode: str):
    # [P0..P4 unused by v2, SPLITS unused, BATCH]
    return [32, 64, 32, 64, 32, 8, 16] if mode in ('bf16', 'q4') else [32, 64, 32, 64, 16, 8, 16]
