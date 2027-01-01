"""Pascal (Aspas RLM v11) family metadata (banked v2 only)."""
from pathlib import Path
from .. import ROOT

FAMILY = 'pascal'
ARCH_ID = 2
VOCAB = 49152
CAPACITY = 32768
BOS_ID = None
EOS_IDS = (0,)
DEFAULT = ROOT / 'models/pascal-mini-base'

def default_params(mode: str):
    # [P0..P4 unused by v2, SPLITS unused, BATCH]
    return [64, 64, 64, 64, 64, 4, 16]
